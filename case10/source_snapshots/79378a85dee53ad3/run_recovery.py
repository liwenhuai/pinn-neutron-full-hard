"""Controlled continuation from an existing checkpoint; separate output only.

No reference data enter training. References are used only to report errors.
"""
import _safe_tmp  # noqa: E402  —— 必须早于 torch（本机 os.remove 被拦截，见文件内说明）
import argparse
import copy
import json
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import train_3d_8region as tr
from case_io import require_six_vacuum


def main():
    p=argparse.ArgumentParser()
    init=p.add_mutually_exclusive_group(required=True)
    init.add_argument('--ckpt')
    init.add_argument('--fresh-config',help='Architecture/case JSON only; random weights, k=1 and uniform initial source')
    p.add_argument('--out',required=True)
    p.add_argument('--source',choices=['grid','net'],default='net')
    p.add_argument('--balance-order',type=int,default=3)
    p.add_argument('--weight-decay',type=float,default=0.)
    p.add_argument('--six-vacuum',action='store_true')
    p.add_argument('--epochs',type=int,default=120)
    p.add_argument('--target-refresh',type=int,default=1,help='Adam fixed-source batch/target reuse interval; resample within each outer')
    p.add_argument('--guidance-interval',type=int,default=1,help='Apply guidance every N Adam steps')
    p.add_argument('--save-every',type=int,default=0,help='Save an additional mid-outer recovery checkpoint every N Adam steps')
    p.add_argument('--outer',type=int,default=4)
    p.add_argument('--outer-offset',type=int,default=-1,
        help='Number of outer iterations already completed before this segment. '
             '-1 (default) reads it from the checkpoint (0 for a fresh run). '
             'Keeps checkpoint numbering, progress accounting and the RNG streams '
             'global, so a segmented continuation is equivalent to one long run.')
    p.add_argument('--allow-existing-out',action='store_true',
        help='Permit writing into an output directory that already holds a run. '
             'The previous segment JSON files are archived under segments/seg_upto_NNN/.')

    p.add_argument('--max-training-hours',type=float,default=0.,help='Stop at a saved outer boundary after this elapsed training budget; zero disables')
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--lr-final-factor',type=float,default=1.)
    p.add_argument('--nested-lr',action='store_true')
    p.add_argument('--outer-lr-final',type=float,default=1e-4)
    p.add_argument('--inner-lr-factor',type=float,default=.1)
    p.add_argument('--lr-inner-span',type=int,default=0,help='Optional full inner schedule length for truncated screening runs; zero uses epochs')
    p.add_argument('--points',type=int,default=4096)
    p.add_argument('--seed-offset',type=int,default=0)
    p.add_argument('--init-seed',type=int,default=90214,
        help='Random seed for network weight initialisation (fresh runs only). '
             'Kept separate from --seed-offset, which drives the sampling stream: '
             'a multi-seed study must vary both.')
    p.add_argument('--implicit-scattering',action='store_true')
    p.add_argument('--moment-weight',type=float,default=0.)
    p.add_argument('--ref-sub',type=int,default=4)
    p.add_argument('--transport-loss',choices=['pde','characteristic','full_characteristic'],default='pde')
    p.add_argument('--char-order',type=int,default=4)
    p.add_argument('--source-grid',type=int,nargs=3,default=[30,30,30])
    p.add_argument('--k-update',choices=['balance','production_ratio'],default='balance')
    p.add_argument('--k-relax',type=float,default=0.5,help='Weight of the new eigenvalue estimate; remaining weight retains the previous k')
    p.add_argument('--checkpoint',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--rod-weight',type=float,default=1.)
    p.add_argument('--local-coordinate-optimizer',action='store_true')
    p.add_argument('--local-coordinate-scale',type=float,default=1.)
    p.add_argument('--sampling',choices=['global','rod_halo','global_stratified_rod'],default='global')
    p.add_argument('--uniform-per-cell',type=int,default=1)
    p.add_argument('--residual-adaptive',action='store_true',help='Residual-weighted replacement of half the extra rod points')
    p.add_argument('--adaptive-domain',choices=['rod','global'],default='rod')
    p.add_argument('--interface-shell-cm',type=float,default=0.0,
        help='>0 时把残差自适应候选池的一部分换成"材料界面薄层"内的点（宽度 cm）。'
             '损失在区域内按采样点取均值，故加密薄层等价于给薄层加权')
    p.add_argument('--interface-shell-frac',type=float,default=0.5,
        help='候选池中薄层点所占比例')
    p.add_argument('--interface-shell-halo',action='store_true',
        help='薄层候选池同时覆盖棒单元的**面相邻**单元（界面两侧都取样）')
    p.add_argument('--optimizer-kind',choices=['adam','lbfgs'],default='adam')
    p.add_argument('--lbfgs-max-iter',type=int,default=20)
    p.add_argument('--lbfgs-edge-points',type=int,default=0)
    p.add_argument('--local-polynomial',action='store_true')
    p.add_argument('--polynomial-coordinate-scale',type=float,default=1.)
    p.add_argument('--backend',choices=['auto','gloo','nccl'],default='auto')
    p.add_argument('--interleaved-shards',action='store_true')
    p.add_argument('--chunk-size',type=int,default=512)
    p.add_argument('--node-batched-execution',action='store_true',help='Equivalent node-batched evaluation with reduced repeated weight storage')
    p.add_argument('--profile-timing',action='store_true',help='Synchronize and record stage times for short benchmark runs')
    p.add_argument('--fast-gradient-sync',action='store_true')
    p.add_argument('--fused-adam',action='store_true')
    p.add_argument('--flat-gradient-clip',action='store_true')
    p.add_argument('--physics-weight',type=float,default=0.)
    p.add_argument('--relative-ray-weight',type=float,default=0.)
    p.add_argument('--symmetry-weight',type=float,default=0.)
    p.add_argument('--outflow-weight',type=float,default=0.)
    p.add_argument('--outflow-points',type=int,default=384)
    p.add_argument('--incoming-trace-weight',type=float,default=0.)
    p.add_argument('--vacuum-lifting',choices=['ie','exact_char','product'])
    p.add_argument('--positivity-weight',type=float,default=0.)
    p.add_argument('--guidance-fixed-source',action=argparse.BooleanOptionalAction,default=False,
        help='Evaluate the guidance PDE term against the frozen phi_old used by full_ray_target, '
             'instead of the current network flux. Removes the inner-iteration objective mismatch.')
    p.add_argument('--edge-points',type=int,default=0)
    p.add_argument('--edge-physics-weight',type=float,default=0.2)
    p.add_argument('--edge-positivity-weight',type=float,default=1000.)
    p.add_argument('--edge-floor',type=float,default=.005)
    p.add_argument('--physics-floor',type=float,default=.05)
    p.add_argument('--physics-boundary-points',type=int,default=168)
    p.add_argument('--physics-rod-pairs',type=int,default=96)
    p.add_argument('--physics-bulk-points',type=int,default=120)
    p.add_argument('--physics-chunk',type=int,default=32)
    p.add_argument('--target-slice',type=int,default=16384,
        help='Rays per full_ray_target call. The pre-computed target is a per-ray '
             'function, so this is numerically exact; it only changes how many tiny '
             'GPU launches are issued. 512 (the old hard-coded value) costs ~14x more '
             'than 32768 for a 6000-point/24-direction batch.')
    p.add_argument('--physics-warmup',type=int,default=5)
    p.add_argument('--keep-outer-checkpoints',action='store_true')
    p.add_argument('--stop-file',default='',help='Finish/save the current outer iteration, then stop when this file exists')
    opt=p.parse_args()
    if not 0<opt.k_relax<=1:p.error('k relaxation must be in (0,1]')
    if opt.flat_gradient_clip and not opt.fast_gradient_sync:p.error('Flat clipping requires cached gradient sync')
    if opt.lr_inner_span and opt.lr_inner_span<opt.epochs:p.error('Learning-rate span cannot be shorter than this run')
    if opt.outer_lr_final<=0 or not 0<opt.inner_lr_factor<=1:p.error('Invalid nested learning rate')
    if opt.max_training_hours<0:p.error('Nonnegative training budget required')
    if opt.residual_adaptive and (opt.sampling!='global_stratified_rod' or opt.optimizer_kind!='adam'):
        p.error('Residual adaptation requires Adam and global_stratified_rod')
    if min(opt.target_refresh,opt.guidance_interval)<1 or opt.save_every<0:p.error('Invalid refresh/save interval')
    if opt.target_refresh>1 and (opt.optimizer_kind!='adam' or opt.transport_loss!='full_characteristic'):
        p.error('Target reuse requires Adam full-characteristic training')
    if not 0<opt.lr_final_factor<=1:p.error('Final learning-rate factor must be in (0,1]')
    if min(opt.epochs,opt.outer,opt.char_order)<1:p.error('Epochs, outer iterations and ray order must be positive')
    if opt.uniform_per_cell<1:p.error('Positive uniform samples per cell required')
    if opt.interface_shell_cm<0:p.error('Interface shell width must be nonnegative')
    if not 0<=opt.interface_shell_frac<=1:p.error('Interface shell fraction must be in [0,1]')
    if opt.lbfgs_edge_points and (opt.lbfgs_edge_points<12 or opt.optimizer_kind!='lbfgs'):
        p.error('L-BFGS edge samples require L-BFGS and at least twelve points')
    if opt.edge_points and opt.edge_points<12:p.error('Edge sampling requires at least twelve points')
    if min(opt.edge_physics_weight,opt.edge_positivity_weight)<0 or opt.edge_floor<=0:p.error('Invalid edge weights/floor')
    guided=opt.edge_points>0 or any(v>0 for v in [opt.physics_weight,opt.relative_ray_weight,opt.symmetry_weight,opt.outflow_weight,opt.incoming_trace_weight,opt.positivity_weight])
    if min(opt.physics_weight,opt.relative_ray_weight,opt.symmetry_weight,opt.outflow_weight,opt.incoming_trace_weight,opt.positivity_weight)<0:
        p.error('Guidance weights must be nonnegative')
    if opt.outflow_points<6:p.error('At least six outflow points required')
    if guided and (opt.transport_loss!='full_characteristic' or opt.optimizer_kind!='adam'):
        p.error('Physics guidance requires full_characteristic and Adam')
    if opt.physics_floor<=0 or min(opt.physics_boundary_points,opt.physics_rod_pairs,opt.physics_bulk_points,opt.physics_chunk)<1 or opt.physics_warmup<0:
        p.error('Invalid physics sampling, floor or warmup')
    from recovery_parallel import RecoveryParallel
    parallel=RecoveryParallel(opt.backend,interleaved=opt.interleaved_shards)
    parallel.fast_gradient_sync=opt.fast_gradient_sync
    if parallel.size>1 and opt.transport_loss!='full_characteristic':
        p.error('Multi-GPU recovery requires full_characteristic')
    if opt.points<parallel.size or opt.chunk_size<1:
        p.error('Need at least one point per rank and a positive chunk size')
    if opt.rod_weight<=0 or (opt.rod_weight!=1 and opt.transport_loss!='full_characteristic'):
        p.error('Positive rod weighting is supported for the full characteristic loss only')
    if opt.local_coordinate_optimizer and (opt.transport_loss!='full_characteristic' or opt.weight_decay!=0):
        p.error('Local coordinate trial requires full characteristic loss and zero weight decay')
    if opt.local_coordinate_scale<=0 or (opt.local_coordinate_scale!=1 and not opt.local_coordinate_optimizer):
        p.error('Positive local coordinate scale requires local coordinate optimizer')
    if opt.sampling!='global' and opt.transport_loss!='full_characteristic':
        p.error('Rod-halo sampling currently requires full characteristic loss')
    if opt.polynomial_coordinate_scale<=0 or (opt.polynomial_coordinate_scale!=1 and not opt.local_coordinate_optimizer):
        p.error('Polynomial scaling requires positive scale and local coordinate optimizer')
    if opt.optimizer_kind=='lbfgs' and (opt.sampling not in ['rod_halo','global_stratified_rod'] or opt.transport_loss!='full_characteristic'):
        p.error('L-BFGS requires fixed-source full transport with stratified or rod-halo samples')
    if opt.transport_loss!='pde' and (opt.implicit_scattering or opt.moment_weight):
        p.error('Characteristic trial uses fixed scattering/fission sources; disable implicit/moment options')
    if opt.balance_order==0 and opt.source_grid!=[30,30,30]:
        p.error('Legacy balance requires the legacy 30-cubed grid')
    if opt.k_update=='production_ratio' and opt.transport_loss=='pde':
        p.error('Production-ratio trial currently requires the characteristic grid-source solver')
    torch.set_num_threads(2)
    torch.manual_seed(opt.init_seed)
    tr.device=parallel.device
    torch.backends.cuda.matmul.allow_tf32=False
    ck={'args':json.loads(Path(opt.fresh_config).read_text(encoding='utf-8'))} if opt.fresh_config else torch.load(opt.ckpt,map_location='cpu',weights_only=False)
    a=SimpleNamespace(**ck['args'])
    a.local_polynomial=getattr(a,'local_polynomial',False) or opt.local_polynomial
    if opt.polynomial_coordinate_scale!=1 and not a.local_polynomial:p.error('Polynomial scaling needs local polynomial features')
    a.initialization_provenance=ck.get('provenance',getattr(a,'initialization_provenance',
        {'kind':'physics_only_checkpoint','checkpoint':opt.ckpt}))
    if opt.fresh_config:
        a.initialization_provenance={'kind':'fresh_random_six_vacuum','config':opt.fresh_config,
            'init_seed':opt.init_seed,'seed_offset':opt.seed_offset,
            'weights_loaded':False,'initial_k':1.,'initial_source':'uniform_one'}
        a.keff_init=1.
    require_six_vacuum(vars(a), 'PINN continuation checkpoint')
    if opt.vacuum_lifting is not None and opt.vacuum_lifting!=a.vacuum_mode:
        a.lifting_transfer={'from':a.vacuum_mode,'to':opt.vacuum_lifting,'checkpoint':opt.ckpt,
                            'note':'same six-vacuum case and weights; representation changes before continuation'}
        a.vacuum_mode=opt.vacuum_lifting
    if opt.incoming_trace_weight and a.vacuum_mode!='ie':p.error('Incoming trace guidance requires IE lifting')
    # A fresh configuration may define a smaller six-vacuum physical case.
    # Existing checkpoints retain their recorded paths.  The former fixed
    # 15x15x16 assignments made a small configuration silently train against
    # the full case, defeating scale-down studies.
    a.case_npz=getattr(a,'case_npz','results/six_vacuum/case_15x15x16_6V.npz')
    if not getattr(a,'ref_path',None):
        a.ref_path=f'results/six_vacuum/reference_6V_s4_{15*opt.ref_sub}x{15*opt.ref_sub}x{16*opt.ref_sub}.npz'
    a.resume=''; a.amp_dtype='fp32'; a.compile=False
    a.use_checkpoint=opt.checkpoint; a.eval_chunk_size=500
    a.fused_adam=False; a.lr=opt.lr; a.weight_decay=opt.weight_decay
    a.phi_old_from_net=opt.source=='net' and opt.transport_loss=='pde'; a.balance_order=opt.balance_order
    a.implicit_scattering=opt.implicit_scattering; a.moment_weight=opt.moment_weight
    a.n_interior=opt.points; a.pde_chunk_size=opt.chunk_size
    a.recovery_world_size=parallel.size
    a.continuation_checkpoint=str(Path(opt.ckpt).resolve()) if opt.ckpt else ''
    case=np.load(a.case_npz,allow_pickle=True)
    require_six_vacuum(case,'PINN case')
    for name in ['x_end','y_end','z_end','interfaces_x','interfaces_y','interfaces_z','sigma_t','sigma_s','nu_sigma_f']:
        if not np.array_equal(np.asarray(getattr(a,name)),case[name]):
            raise ValueError(f'Continuation checkpoint differs from the canonical physical case: {name}')
    with np.load(a.ref_path) as reference:
        require_six_vacuum(reference,'PINN reference')
    a.mat_map=case['mat_map']; a.mat_names=list(case['mat_names'])
    for name,value in vars(opt).items():
        if name.startswith(('physics_','edge_')) or name in ['relative_ray_weight','symmetry_weight','outflow_weight','outflow_points','incoming_trace_weight','positivity_weight']:
            setattr(a,name,value)
    guidance_sampler=None
    if guided or opt.lbfgs_edge_points:
        from physics_guidance import GuidanceSampler,validate_xy_symmetry
        if opt.symmetry_weight:validate_xy_symmetry(a)
        guidance_sampler=GuidanceSampler(a,tr.device)
    a.guidance_fixed_source=opt.guidance_fixed_source
    a.source_grid_n=opt.source_grid
    a.transport_loss=opt.transport_loss; a.char_order=opt.char_order; a.k_update=opt.k_update
    out=Path(opt.out)
    if opt.outer_offset<0:
        opt.outer_offset=int(ck.get('outer_iter',0)) if not opt.fresh_config else 0
    total_outer=opt.outer_offset+opt.outer
    if (out/'history.json').exists() or (out/'latest.pt').exists():
        if not opt.allow_existing_out:
            raise FileExistsError(f'Refusing to overwrite an existing run: {out}')
        # ⚠ 归档**必须只有 rank0 做，且逐项容错**（2026-10-03 实测事故）：
        # 原先四个 rank 都执行 stale.replace()，互相抢文件 —— rank1 报
        # FileNotFoundError（源已被别的 rank 移走）、rank3 报 PermissionError
        # [WinError 5]（目标被占用），两个 rank 直接退出，4 卡 DDP 退化成
        # 不完整的进程组并挂在集合通信上（日志无 OOM、无 NCCL 报错，只是不再前进）。
        # 从空目录起跑不会触发（没有 *.json 可归档），所以这是**续跑专属**陷阱。
        if parallel.rank==0:
            archive=out/'segments'/f'seg_upto_{int(opt.outer_offset):03d}'
            archive.mkdir(parents=True,exist_ok=True)
            for stale in sorted(out.glob('*.json')):
                try:
                    stale.replace(archive/stale.name)
                except Exception as exc:
                    print(f'WARNING: archiving {stale.name} failed ({exc}); leaving in place',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    sources=['run_recovery.py','net3d_8region.py','train_3d_8region.py',
             'characteristic_loss.py','full_characteristic_loss.py','transport_quadrature.py','local_coordinate_optimizer.py',
             'recovery_sampling.py','recovery_parallel.py','physics_guidance.py','vacuum_trace_guidance.py','exact_vacuum_lifting.py']
    def write_json(name,value):
        if parallel.rank==0:
            payload=json.dumps(value,indent=2)
            target=out/name
            try:
                temporary=out/(name+'.partial')
                temporary.write_text(payload,encoding='utf-8')
                temporary.replace(target)
            except Exception:
                # 本机 safe-delete 保护会间歇性拦截 .partial 的重命名
                # （表现为 file-delete 被拒 / WinError 5）。progress、history 之类
                # 只是监控产物，绝不能因此终止 18 小时的训练：
                # 退化成直接覆写目标文件。
                try:
                    target.write_text(payload,encoding='utf-8')
                except Exception:
                    pass
    write_json('source_hashes.json',{name:hashlib.sha256(
        (Path(__file__).resolve().parent/name).read_bytes()).hexdigest() for name in sources})
    if parallel.rank==0:
        snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
        for name in sources:(snapshot/name).write_bytes((Path(__file__).resolve().parent/name).read_bytes())
    t=tr.SourceIterationTrainer3D(a)
    t.model_raw.node_batched_execution=opt.node_batched_execution
    a.rod_weight=opt.rod_weight
    a.sampling=opt.sampling
    t.loss_region_weights=torch.ones(t.n_regions,device=tr.device)
    if opt.rod_weight!=1:
        rod_id=[str(name) for name in a.mat_names].index('ROD')
        t.loss_region_weights[torch.as_tensor(a.mat_map.reshape(-1)==rod_id,device=tr.device)]=opt.rod_weight
    if not opt.fresh_config:t.model_raw.load_state_dict(ck['model_state_dict'])
    a.local_coordinate_optimizer=opt.local_coordinate_optimizer
    a.local_coordinate_scale=opt.local_coordinate_scale
    a.polynomial_coordinate_scale=opt.polynomial_coordinate_scale
    coordinate_transform=None
    if opt.local_coordinate_optimizer:
        from local_coordinate_optimizer import LocalCoordinateTransform
        coordinate_transform=LocalCoordinateTransform.from_model(t.model_raw,opt.local_coordinate_scale,opt.polynomial_coordinate_scale)
    t.optimizer=torch.optim.Adam(t.model.parameters(),lr=opt.lr,weight_decay=opt.weight_decay,foreach=not opt.fused_adam,fused=opt.fused_adam)
    # Adam carries momentum/variance across outer boundaries (the lbfgs-only
    # state.clear() never runs here), so a continuation that drops the saved
    # state is not equivalent to one uninterrupted run.
    opt.optimizer_state_restored=False
    if not opt.fresh_config and ck.get('optimizer_state_dict'):
        try:
            t.optimizer.load_state_dict(ck['optimizer_state_dict'])
            opt.optimizer_state_restored=True
        except Exception as exc:
            print(f'WARNING: optimizer state not restored ({exc}); Adam restarts cold',flush=True)
    t.k_eff=torch.tensor(1. if opt.fresh_config else float(ck['k_eff']),device=tr.device)
    t.phi_old=torch.ones(a.source_grid_n,device=tr.device) if opt.fresh_config else torch.tensor(ck['phi_old'],device=tr.device,dtype=torch.float32)
    if tuple(t.phi_old.shape)!=tuple(a.source_grid_n):
        t.phi_old=torch.nn.functional.interpolate(t.phi_old[None,None],size=a.source_grid_n,
            mode='trilinear',align_corners=True)[0,0]
    del ck
    edges=[[0.,*getattr(a,'interfaces_'+ax),getattr(a,ax+'_end')] for ax in 'xyz']
    sample_points=t.sample_interior
    if opt.sampling=='rod_halo':
        rod_id=[str(name) for name in a.mat_names].index('ROD')
        rods=torch.as_tensor(np.flatnonzero(a.mat_map.reshape(-1)==rod_id),device=tr.device)
        sampling_cells=torch.arange(t.n_regions,device=tr.device) if opt.adaptive_domain=='global' else rods
        cell_nodes=t.model_raw._cell_nodes_t
        active_nodes=torch.unique(cell_nodes[rods])
        halo=torch.nonzero(torch.isin(cell_nodes,active_nodes).any(1),as_tuple=True)[0]
        active_set=set(active_nodes.cpu().tolist())
        for i,net in enumerate(t.model_raw.node_nets):
            for parameter in net.parameters():parameter.requires_grad_(i in active_set)
        t.model_raw.invalidate_weight_cache()
        if opt.local_coordinate_optimizer:
            coordinate_transform=LocalCoordinateTransform.from_model(t.model_raw,opt.local_coordinate_scale,opt.polynomial_coordinate_scale)
        limits=[torch.as_tensor(e,device=tr.device,dtype=torch.float32) for e in edges]
        def sample_points():
            # Half the points resolve rod interiors; the surrounding support
            # cells constrain shared node networks on the fuel side as well.
            nr=opt.points//2
            ids=torch.cat((rods[torch.randint(len(rods),(nr,),device=tr.device)],
                halo[torch.randint(len(halo),(opt.points-nr,),device=tr.device)]))
            ny,nz=len(edges[1])-1,len(edges[2])-1
            ind=[ids//(ny*nz),(ids//nz)%ny,ids%nz]
            lo=torch.stack([e[i] for e,i in zip(limits,ind)],1)
            hi=torch.stack([e[i+1] for e,i in zip(limits,ind)],1)
            xyz=lo+(hi-lo)*torch.rand(opt.points,3,device=tr.device)
            return xyz.unbind(1)
        write_json('sampling_regions.json',{'rod_cells':len(rods),'halo_cells':len(halo),
            'active_nodes':len(active_nodes),'reference_used_in_sampling':False})
    elif opt.sampling=='global_stratified_rod':
        adaptive_history=[]
        from recovery_sampling import stratified_rod_points
        rod_id=[str(name) for name in a.mat_names].index('ROD')
        rods=torch.as_tensor(np.flatnonzero(a.mat_map.reshape(-1)==rod_id),device=tr.device)
        mat_map_flat=torch.as_tensor(np.asarray(a.mat_map).reshape(-1),device=tr.device)
        _nc=[len(e)-1 for e in edges]
        from recovery_sampling import rod_halo_cells
        halo_np=rod_halo_cells(np.flatnonzero(a.mat_map.reshape(-1)==rod_id),_nc)
        shell_cells=torch.as_tensor(
            np.concatenate([np.flatnonzero(a.mat_map.reshape(-1)==rod_id),halo_np]),
            device=tr.device) if opt.interface_shell_halo else None
        sampling_cells=torch.arange(t.n_regions,device=tr.device) if opt.adaptive_domain=='global' else rods
        if opt.points<t.n_regions*opt.uniform_per_cell:p.error('Insufficient batch size for requested samples per cell')
        limits=[torch.as_tensor(e,device=tr.device,dtype=torch.float32) for e in edges]
        # ---- 界面薄层的独立注入路径（2026-10-01 新增）--------------------------
        # 原实现里 shell_cells **只**在 adaptive_rod_points 内部被使用，
        # 也就是说不开 --residual-adaptive 时，--interface-shell-cm/frac/halo
        # 三个开关全部是空转：薄层点一个都不会进采样池。已实测后果：
        # E5 的 S 臂（rod 域 + 薄层 + halo，未开 RA）与 C′ 臂逐位相同
        #   -> s2-S 与 s2-C 的 outer_317.pt sha256 完全一致。
        # 这里补一条与 RA 无关的路径：把末尾 _n_shell 个"额外"点换成
        # 界面薄层内的点（界面两侧，因 halo 含棒单元的面邻居）。
        # 损失在区域内按实际采样点取均值，故等价于给薄层加权。
        # RNG 用 fork_rng 隔离并单独播种，对照臂的随机流逐位不变。
        _ncell=int(_nc[0]*_nc[1]*_nc[2])
        _extra=max(0,opt.points-_ncell*opt.uniform_per_cell)
        _n_shell=int(_extra*opt.interface_shell_frac) if (
            shell_cells is not None and opt.interface_shell_cm>0) else 0
        _shell_stat={'calls':0,'last':0,'min':None}
        def sample_points():
            xyz=stratified_rod_points(limits,sampling_cells,opt.points,opt.uniform_per_cell)
            if _n_shell>0:
                from recovery_sampling import interface_shell_points
                devs=[xyz.device.index] if xyz.device.type=='cuda' else []
                with torch.random.fork_rng(devices=devs):
                    torch.manual_seed(7730000+opt.seed_offset+_shell_stat['calls'])
                    sh=interface_shell_points(limits,mat_map_flat,_nc,shell_cells,_n_shell,
                                              opt.interface_shell_cm,xyz.device)
                _shell_stat['calls']+=1
                m=int(sh.shape[0])
                _shell_stat['last']=m
                _shell_stat['min']=m if _shell_stat['min'] is None else min(_shell_stat['min'],m)
                if _shell_stat['calls']==1:
                    print(json.dumps({'shell_inject_first_batch':m,'shell_requested':_n_shell,
                                      'shell_cm':opt.interface_shell_cm,
                                      'shell_cells':int(shell_cells.numel())}),flush=True)
                if m:
                    xyz=torch.cat([xyz[:-m],sh[:m]],0)
            return xyz.unbind(1)
        write_json('sampling_regions.json',{'rod_cells':len(rods),
            'guaranteed_cells_per_batch':t.n_regions,'uniform_points_per_cell':opt.uniform_per_cell,
            'extra_points':opt.points-t.n_regions*opt.uniform_per_cell,'adaptive_domain':opt.adaptive_domain,
            'active_nodes':len(t.model_raw.node_nets),'reference_used_in_sampling':False,
            'shell_cells':None if shell_cells is None else int(shell_cells.numel()),
            'shell_cm':opt.interface_shell_cm,'shell_frac':opt.interface_shell_frac,
            'shell_points_per_batch':_n_shell})
    a.optimizer_kind=opt.optimizer_kind;a.lbfgs_max_iter=opt.lbfgs_max_iter
    if opt.optimizer_kind=='lbfgs':
        t.optimizer=torch.optim.LBFGS([p for p in t.model.parameters() if p.requires_grad],
            lr=opt.lr,max_iter=opt.lbfgs_max_iter,history_size=10,line_search_fn='strong_wolfe')
    mu=torch.stack((t.mu_x,t.mu_y,t.mu_z),1)
    from transport_quadrature import balance_integrals
    grid=torch.stack(torch.meshgrid(t.x_grid,t.y_grid,t.z_grid,indexing='ij'),-1).reshape(-1,3)
    def set_source():
        t.model.eval()
        phi=parallel.evaluate_scalar_field(t.evaluate_scalar_flux,grid).reshape(*a.source_grid_n).clamp_min(0)
        scale=phi.mean().item()
        if a.phi_old_from_net:
            if t.model_old is None:
                t.model_old=copy.deepcopy(t.model_raw)
                for v in t.model_old.parameters(): v.requires_grad_(False)
            else: t.model_old.load_state_dict(t.model_raw.state_dict())
            t.model_old.eval(); t.phi_old_scale=scale
        t.phi_old=phi/max(scale,1e-12)
        parallel.broadcast(t.phi_old)
        return scale
    def metrics():
        t.model.eval()
        P,A,L=balance_integrals(t.model,edges,mu,t.w,t.sigma_a,t.nu_sigma_f,order=opt.balance_order or 3,chunk=500,parallel=parallel)
        ref_xyz=torch.stack((t.ref_X_flat,t.ref_Y_flat,t.ref_Z_flat),1)
        pred=parallel.evaluate_scalar_field(t.evaluate_scalar_flux,ref_xyz).reshape(len(t.ref_x),len(t.ref_y),len(t.ref_z))
        target=t.ref_phi.permute(2,1,0)
        rel=torch.linalg.vector_norm(pred/pred.mean()-target/target.mean())/torch.linalg.vector_norm(target/target.mean())
        ids=t.region_idx(t.ref_X_flat,t.ref_Y_flat,t.ref_Z_flat)
        mats=torch.as_tensor(a.mat_map.reshape(-1),device=tr.device)[ids]
        pn=(pred/pred.mean()).reshape(-1);rn=(target/target.mean()).reshape(-1)
        by_material={}
        for mid,name in enumerate(a.mat_names):
            mask=mats==mid
            by_material[str(name)]={'relative_l2':float(torch.linalg.vector_norm(pn[mask]-rn[mask])/torch.linalg.vector_norm(rn[mask])),
                'mean_flux_ratio':float(pn[mask].mean()/rn[mask].mean())}
        return {'k':float(t.k_eff),'k_balance':float(P/(A+L)),'balance_defect':float((P/t.k_eff-A-L)/(P/t.k_eff)),'ref_k':t.ref_keff,'flux_l2':float(rel),'production':float(P),'absorption':float(A),'leakage':float(L),'by_material':by_material}
    def guidance_check():
        # A reproducible held-out set, never passed to the optimizer.
        from physics_guidance import compute_physics_guidance
        points,labels,weights=guidance_sampler.sample(opt.physics_boundary_points,opt.physics_rod_pairs,opt.physics_bulk_points,710319)
        checks={}
        for group,label in enumerate(['vacuum_layer','rod_interface_pairs','bulk']):
            mask=labels==group
            xyz=points[mask];qw=torch.full((len(xyz),),1./len(xyz),device=tr.device)
            xyz,qw=parallel.shard((xyz,qw))
            vals=compute_physics_guidance(t,xyz,qw,1.,1.,1.,opt.physics_floor,opt.physics_chunk,backward=False,positivity_weight=1.,fixed_source=opt.guidance_fixed_source)
            vals=parallel.sum(vals)
            checks[label]={key:float(v.sqrt()) for key,v in zip(['scaled_pde_rms','relative_ray_rms','symmetry_rms','negative_rms'],vals)}
        if opt.outflow_weight:
            from physics_guidance import compute_outflow_guidance
            q,n,w=parallel.shard(guidance_sampler.surface(opt.outflow_points,919123))
            vals=parallel.sum(compute_outflow_guidance(t,q,n,w,backward=False))
            checks['outflow']={key:float(v.sqrt()) for key,v in zip(['angular_rms','current_rms'],vals)}
        if opt.incoming_trace_weight:
            from vacuum_trace_guidance import compute_trace_guidance
            q,n,w=parallel.shard(guidance_sampler.surface(opt.outflow_points,919123))
            value=parallel.sum(compute_trace_guidance(t,q,n,w,backward=False))
            checks['incoming_trace']={'scaled_rms':float(value.sqrt())}
        if opt.edge_points:
            q,w=parallel.shard(guidance_sampler.edge_layers(opt.edge_points,917317))
            vals=parallel.sum(compute_physics_guidance(t,q,w,1.,0.,0.,opt.edge_floor,opt.physics_chunk,
                backward=False,positivity_weight=1.,fixed_source=opt.guidance_fixed_source))
            checks['edge_layers']={'scaled_pde_rms':float(vals[0].sqrt()),'negative_rms':float(vals[3].sqrt())}
        return checks
    history=[dict(outer=opt.outer_offset,**metrics())]
    write_json('run.json',dict(vars(opt),world_size=parallel.size))
    write_json('history.json',history)
    print('INITIAL',history[-1],flush=True)
    if not opt.fresh_config and (a.phi_old_from_net or opt.six_vacuum or opt.transport_loss!='pde'): set_source()
    if opt.fresh_config and parallel.rank==0:t.save_checkpoint(str(out/'initial_random.pt'),0)
    guidance_history=[]
    if guided:
        guidance_history.append(dict(outer=opt.outer_offset,groups=guidance_check()))
        write_json('guidance_history.json',guidance_history)
    start=time.time()
    training_history=[]
    for outer in range(1,opt.outer+1):
        gouter=opt.outer_offset+outer
        old_production=None
        if opt.k_update=='production_ratio':
            from transport_quadrature import tensor_rule
            with torch.no_grad():
                qp,qw=tensor_rule(edges,opt.balance_order or 3,tr.device)
                ids=t.region_idx(*qp.unbind(1))
                old_production=float((t.nu_sigma_f[ids]*t._interp_phi_old(*qp.unbind(1))*qw).sum())
        t.model.train()
        fixed_xyz=None;fixed_targets=None;closure_state={'count':0}
        if opt.optimizer_kind=='lbfgs':
            if gouter>1:t.optimizer.state.clear()
            from full_characteristic_loss import full_ray_target,compute_full_characteristic_loss
            torch.manual_seed(90214+opt.seed_offset+gouter*100000)
            fixed_xyz=sample_points()
            if opt.lbfgs_edge_points:
                ep,_=guidance_sampler.edge_layers(opt.lbfgs_edge_points,61793+opt.seed_offset+gouter*100000)
                fixed_xyz=torch.cat((torch.stack(fixed_xyz,1),ep)).unbind(1)
            fixed_count=len(fixed_xyz[0])
            fixed_counts=torch.bincount(t.region_idx(*fixed_xyz),minlength=t.n_regions)
            fixed_xyz=parallel.shard(fixed_xyz)
            fp=torch.stack(fixed_xyz,1).repeat_interleave(len(t.w),0)
            fm=mu.repeat(len(fixed_xyz[0]),1)
            fixed_targets=torch.cat([full_ray_target(t,p,d,opt.char_order)
                for p,d in zip(fp.split(1024),fm.split(1024))])
        for ep in range(opt.epochs):
            profile={}
            profile_wall_start=time.time()
            if opt.profile_timing:torch.cuda.reset_peak_memory_stats()
            def stamp(label):
                if opt.profile_timing:
                    torch.cuda.synchronize();profile[label]=time.perf_counter()
            stamp('start')
            fraction=((gouter-1)*opt.epochs+ep)/max(1,total_outer*opt.epochs-1)
            current_lr=opt.lr*(opt.lr_final_factor**fraction)
            if opt.nested_lr:
                current_lr=opt.lr*(opt.outer_lr_final/opt.lr)**((gouter-1)/max(1,total_outer-1))*opt.inner_lr_factor**(ep/max(1,(opt.lr_inner_span or opt.epochs)-1))
            for group in t.optimizer.param_groups:group['lr']=current_lr
            if opt.optimizer_kind=='lbfgs':
                if coordinate_transform is not None:coordinate_transform.to_local(transform_grad=False)
                def closure():
                    if coordinate_transform is not None:coordinate_transform.to_global()
                    t.model_raw.invalidate_weight_cache();t.optimizer.zero_grad(set_to_none=True)
                    loss,mean=compute_full_characteristic_loss(t,*fixed_xyz,a.pde_chunk_size,opt.char_order,
                        targets=fixed_targets,region_counts=fixed_counts)
                    if parallel.size>1:
                        parallel.sync_gradients(t.model)
                        values=parallel.sum(torch.tensor([loss,mean*len(fixed_xyz[0])],device=tr.device,dtype=torch.float64))
                        loss,mean=float(values[0]),float(values[1])/fixed_count
                    if not np.isfinite(loss):raise FloatingPointError('Nonfinite global L-BFGS objective')
                    if coordinate_transform is not None:coordinate_transform.to_local()
                    closure_state.update(count=closure_state['count']+1,loss=loss,mean=mean)
                    if closure_state['count']%10==0 and parallel.rank==0:
                        print(json.dumps({'outer':gouter,'epoch':ep,'closure':closure_state['count'],
                            'loss':loss,'seconds':time.time()-start}),flush=True)
                    return torch.tensor(loss,device=tr.device,dtype=torch.float64)
                try:
                    t.optimizer.step(closure)
                finally:
                    if coordinate_transform is not None and coordinate_transform.is_local:coordinate_transform.to_global()
                t.model_raw.invalidate_weight_cache()
                record={'outer':gouter,'epoch':ep,'last_closure_loss':closure_state['loss'],
                    'closure_evaluations':closure_state['count'],
                    'optimizer_iterations':int(next(iter(t.optimizer.state.values())).get('n_iter',0)),
                    'seconds':time.time()-start}
                training_history.append(record);write_json('training_history.json',training_history)
                if parallel.rank==0:print(json.dumps(record),flush=True)
                continue
            t.optimizer.zero_grad(set_to_none=True)
            # Sampling must be identical before sharding, independent of any
            # rank-local CUDA RNG consumption during the preceding backward.
            torch.manual_seed(90214+opt.seed_offset+gouter*100000+ep)
            if opt.target_refresh==1 or ep%opt.target_refresh==0:
                x,y,z=sample_points()
                if opt.residual_adaptive:
                    from recovery_sampling import adaptive_rod_points
                    xyz,stats=adaptive_rod_points(t,limits,sampling_cells,torch.stack((x,y,z),1),parallel,
                        8100000+gouter*100000+ep,opt.physics_chunk,opt.physics_floor,opt.uniform_per_cell,
                        shell_cm=opt.interface_shell_cm,shell_frac=opt.interface_shell_frac,
                        mat_map_flat=mat_map_flat,shell_cells=shell_cells)
                    x,y,z=xyz.unbind(1)
                    adaptive_history.append(dict(outer=gouter,step=ep+1,**stats))
                    write_json('adaptive_history.json',adaptive_history)
            if opt.transport_loss=='full_characteristic':
                from full_characteristic_loss import compute_full_characteristic_loss, full_ray_target
                if opt.target_refresh==1 or ep%opt.target_refresh==0:
                    counts=torch.bincount(t.region_idx(x,y,z),minlength=t.n_regions)
                    x,y,z=parallel.shard((x,y,z))
                    cached_targets=None
                    if opt.target_refresh>1:
                        pc=torch.stack((x,y,z),1).repeat_interleave(len(t.w),0)
                        directions=mu.repeat(len(x),1)
                        cached_targets=torch.cat([full_ray_target(t,pc[i:i+opt.target_slice],directions[i:i+opt.target_slice],opt.char_order)
                                                  for i in range(0,len(pc),opt.target_slice)])
                stamp('sample_and_targets')
                loss,mean=compute_full_characteristic_loss(t,x,y,z,a.pde_chunk_size,opt.char_order,region_counts=counts,targets=cached_targets)
                stamp('main_backward')
                guidance_stats=torch.zeros(3,device=tr.device,dtype=torch.float64)
                outflow_stats=torch.zeros(2,device=tr.device,dtype=torch.float64)
                trace_stat=torch.zeros((),device=tr.device,dtype=torch.float64)
                edge_stats=torch.zeros(4,device=tr.device,dtype=torch.float64)
                guidance_active=guided and ep%opt.guidance_interval==0
                if guidance_active:
                    from physics_guidance import compute_physics_guidance
                    points,_,weights=guidance_sampler.sample(opt.physics_boundary_points,opt.physics_rod_pairs,opt.physics_bulk_points,61517+opt.seed_offset+gouter*100000+ep)
                    points,weights=parallel.shard((points,weights))
                    warmup=min(1.,((gouter-1)*opt.epochs+ep+1)/max(1,opt.physics_warmup))
                    guidance_stats=compute_physics_guidance(t,points,weights,
                        opt.physics_weight*warmup,opt.relative_ray_weight*warmup,opt.symmetry_weight*warmup,
                        opt.physics_floor,opt.physics_chunk,positivity_weight=opt.positivity_weight*warmup,
                        fixed_source=opt.guidance_fixed_source)
                    if opt.outflow_weight:
                        from physics_guidance import compute_outflow_guidance
                        q,n,w=parallel.shard(guidance_sampler.surface(opt.outflow_points,81791+opt.seed_offset+gouter*100000+ep))
                        outflow_stats=compute_outflow_guidance(t,q,n,w,opt.outflow_weight*warmup,opt.physics_floor,opt.physics_chunk)
                    if opt.incoming_trace_weight:
                        from vacuum_trace_guidance import compute_trace_guidance
                        q,n,w=parallel.shard(guidance_sampler.surface(opt.outflow_points,81791+opt.seed_offset+gouter*100000+ep))
                        trace_stat=compute_trace_guidance(t,q,n,w,opt.incoming_trace_weight*warmup,opt.physics_floor,opt.physics_chunk)
                    if opt.edge_points:
                        q,w=parallel.shard(guidance_sampler.edge_layers(opt.edge_points,91351+opt.seed_offset+gouter*100000+ep))
                        edge_stats=compute_physics_guidance(t,q,w,opt.edge_physics_weight*warmup,0.,0.,
                            opt.edge_floor,opt.physics_chunk,positivity_weight=opt.edge_positivity_weight*warmup,
                            fixed_source=opt.guidance_fixed_source)
                stamp('guidance_backward')
                if parallel.size>1:
                    parallel.sync_gradients(t.model)
                    stats=parallel.sum(torch.tensor([loss,mean*len(x)],device=tr.device,dtype=torch.float64))
                    loss,mean=float(stats[0]),float(stats[1])/opt.points
                    guidance_stats=parallel.sum(guidance_stats)
                    outflow_stats=parallel.sum(outflow_stats)
                    trace_stat=parallel.sum(trace_stat)
                    edge_stats=parallel.sum(edge_stats)
            elif opt.transport_loss=='characteristic':
                from characteristic_loss import compute_characteristic_loss
                loss,mean=compute_characteristic_loss(t,x,y,z,a.pde_chunk_size,opt.char_order)
            else:
                loss,mean=t.compute_pde_loss_fixed_source_chunked(x,y,z,a.pde_chunk_size,1.)
            stamp('communication')
            if coordinate_transform is not None:coordinate_transform.to_local()
            try:
                norm=parallel.clip_cached_gradients(t.model,a.grad_clip) if opt.flat_gradient_clip else torch.nn.utils.clip_grad_norm_(t.model.parameters(),a.grad_clip,foreach=True,error_if_nonfinite=True)
                t.optimizer.step()
            finally:
                if coordinate_transform is not None:coordinate_transform.to_global()
            t.model_raw.invalidate_weight_cache()
            stamp('optimizer')
            if opt.profile_timing:
                keys=list(profile)
                stages={keys[i]:profile[keys[i]]-profile[keys[i-1]] for i in range(1,len(keys))}
                timing=dict(outer=gouter,epoch=ep,seconds=stages,wall_start=profile_wall_start,wall_end=time.time(),rank=parallel.rank,
                    peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
                filename='stage_timing.jsonl' if parallel.rank==0 else f'stage_timing_rank{parallel.rank}.jsonl'
                with (out/filename).open('a',encoding='utf-8') as f:f.write(json.dumps(timing)+'\n')
            if guided:
                record={'outer':gouter,'epoch':ep,'absolute_ray_loss':loss,'guidance_mse':guidance_stats.tolist(),
                        'guidance_applied':guidance_active,
                        'learning_rate':current_lr,
                        'outflow_mse':outflow_stats.tolist(),
                        'incoming_trace_mse':float(trace_stat),
                        'edge_mse':edge_stats.tolist(),
                        'guidance_warmup':warmup,'grad_norm':float(norm),'seconds':time.time()-start}
                training_history.append(record)
                if ep%20==0 or ep==opt.epochs-1:write_json('training_history.json',training_history)
            if opt.save_every and (ep+1)%opt.save_every==0 and parallel.rank==0:
                a.mid_outer_progress={'outer':gouter,'completed_inner':ep+1,'source_is_frozen':True,
                                      'note':'Emergency snapshot; not a completed outer iteration'}
                t.save_checkpoint(str(out/'in_progress.pt'),gouter-1)
            if ep%20==0 or ep==opt.epochs-1:
                write_json('progress.json',{'status':'training','outer':gouter,'completed_inner':ep+1,
                    'completed_updates':(gouter-1)*opt.epochs+ep+1,'planned_updates':total_outer*opt.epochs,
                    'elapsed_training_seconds':time.time()-start})
            if ep%20==0 or ep==opt.epochs-1:
                log={'outer':gouter,'epoch':ep,'loss':loss,'phi_mean':mean,'grad_norm':float(norm),'seconds':time.time()-start}
                if guided:log.update(guidance_mse=guidance_stats.tolist(),guidance_warmup=warmup)
                if parallel.rank==0:print(json.dumps(log),flush=True)
        m=metrics()
        if opt.transport_loss=='full_characteristic':
            # Fresh positions, same fixed source, equal regional normalization.
            # This evaluation neither backpropagates nor selects line-search steps.
            torch.manual_seed(932719)
            validation_xyz=sample_points()
            validation_counts=torch.bincount(t.region_idx(*validation_xyz),minlength=t.n_regions)
            validation_xyz=parallel.shard(validation_xyz)
            with torch.no_grad():
                val,_=compute_full_characteristic_loss(t,*validation_xyz,a.pde_chunk_size,opt.char_order,
                    region_counts=validation_counts,backward=False)
            m['heldout_fixed_source_loss']=float(parallel.sum(torch.tensor(val,device=tr.device,dtype=torch.float64)))
        if opt.balance_order==0:
            with torch.no_grad():
                phi=t.evaluate_scalar_flux(*grid.unbind(1)).clamp_min(0)
                ids=t.region_idx(*grid.unbind(1))
                q=torch.ones(30,device=tr.device);q[[0,-1]]=.5
                v=(q[:,None,None]*q[None,:,None]*q[None,None,:]).ravel()*a.x_end*a.y_end*a.z_end/29**3
                kb=float((t.nu_sigma_f[ids]*phi*v).sum()/((t.sigma_a[ids]*phi*v).sum()+t.compute_leakage()))
        else: kb=m['k_balance']
        if opt.k_update=='production_ratio':
            kb=float(t.k_eff)*m['production']/max(old_production,1e-12)
            m['old_source_production']=old_production; m['k_ratio_target']=kb
        t.k_eff.fill_((1-opt.k_relax)*float(t.k_eff)+opt.k_relax*kb)
        parallel.broadcast(t.k_eff)
        set_source()
        m.update(outer=gouter,k_updated=float(t.k_eff));history.append(m)
        m['balance_defect_updated']=1-float(t.k_eff)/m['k_balance']
        if guided:
            guidance_history.append(dict(outer=gouter,groups=guidance_check()))
            write_json('guidance_history.json',guidance_history)
        write_json('history.json',history)
        if parallel.rank==0:
            if hasattr(a,'mid_outer_progress'):del a.mid_outer_progress
            t.save_checkpoint(str(out/'latest.pt'),gouter)
            if opt.keep_outer_checkpoints:t.save_checkpoint(str(out/f'outer_{gouter:03d}.pt'),gouter)
        print('OUTER',m,flush=True)
        budget_reached=opt.max_training_hours>0 and time.time()-start>=opt.max_training_hours*3600
        stop=torch.tensor(int((bool(opt.stop_file) and Path(opt.stop_file).exists()) or budget_reached),device=tr.device)
        parallel.broadcast(stop)
        if int(stop):
            write_json('stop_status.json',{'status':'stopped_at_saved_outer','completed_outer':gouter,
                'planned_outer':total_outer,'stop_file':opt.stop_file,'time_budget_reached':budget_reached})
            break
    write_json('run.json',dict(vars(opt),world_size=parallel.size))
    write_json('completion.json',{'status':'completed' if gouter==total_outer else 'stopped',
        'completed_outer':gouter,'inner_per_outer':opt.epochs,'completed_updates':gouter*opt.epochs,
        'elapsed_training_seconds':time.time()-start})
    parallel.close()


if __name__=='__main__':main()
