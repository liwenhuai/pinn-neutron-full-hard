"""Physics-only guidance for six-vacuum recovery; no reference solution inputs.

Loss weights are global per-point weights. Shards SUM their gradients, even
when a rank contains only one sampling group. Source-based scales are frozen
within an outer iteration; the current scalar scattering source remains in
the autograd graph.
"""
import numpy as np
import torch
from case_io import require_six_vacuum
from full_characteristic_loss import full_ray_target


def validate_xy_symmetry(a):
    require_six_vacuum(vars(a), 'Symmetry guidance')
    if a.x_end != a.y_end:
        raise ValueError('XY symmetry requires a square transverse domain')
    ex=np.array([0.,*a.interfaces_x,a.x_end]);ey=np.array([0.,*a.interfaces_y,a.y_end])
    if not (np.allclose(ex,ey) and np.allclose(ex,a.x_end-ex[::-1])):
        raise ValueError('XY material edges are not symmetric')
    shape=(len(ex)-1,len(ey)-1,len(a.interfaces_z)+1)
    for name in ['mat_map','sigma_t','sigma_s','nu_sigma_f']:
        field=np.asarray(getattr(a,name)).reshape(shape)
        if not (np.array_equal(field,field[::-1]) and np.array_equal(field,field[:,::-1])
                and np.array_equal(field,field.transpose(1,0,2))):
            raise ValueError('XY symmetry incompatible with '+name)


def transform_xy(points,directions,kind,length):
    """Three D4 generators; transform spatial and angular coordinates together."""
    if kind==0:
        return torch.stack((length-points[:,0],points[:,1],points[:,2]),1),torch.stack((-directions[:,0],directions[:,1],directions[:,2]),1)
    if kind==1:
        return torch.stack((points[:,0],length-points[:,1],points[:,2]),1),torch.stack((directions[:,0],-directions[:,1],directions[:,2]),1)
    if kind==2:
        return points[:,[1,0,2]],directions[:,[1,0,2]]
    raise ValueError('Unknown symmetry generator')


class GuidanceSampler:
    def __init__(self,a,device):
        require_six_vacuum(vars(a),'Guidance sampler')
        self.edges=[torch.tensor([0.,*getattr(a,'interfaces_'+ax),getattr(a,ax+'_end')],device=device,dtype=torch.float32) for ax in 'xyz']
        self.ends=torch.tensor([a.x_end,a.y_end,a.z_end],device=device,dtype=torch.float32)
        self.delta=float(a.delta)
        if not 0<self.delta<min(a.x_end,a.y_end,a.z_end)/8:
            raise ValueError('Guidance requires a positive, geometrically small vacuum buffer')
        mat=np.asarray(a.mat_map);rod=list(map(str,a.mat_names)).index('ROD')
        self.faces=[]
        for axis in range(3):
            faces=[]
            for index in np.argwhere(mat==rod):
                for side in [0,1]:
                    other=index.copy();other[axis]+=2*side-1
                    if not np.all((other>=0)&(other<mat.shape)):
                        raise ValueError('Rod-interface guidance currently requires interior rods')
                    if mat[tuple(other)]!=rod:faces.append([*index,side])
            if not faces:raise ValueError('No exposed rod faces on axis '+str(axis))
            self.faces.append(torch.tensor(faces,device=device,dtype=torch.long))

    def boundary(self,count,generator):
        dev=self.ends.device
        q=torch.rand(count,3,device=dev,generator=generator)*self.ends
        # Stratify BOTH face and depth. Includes the entire Hermite support,
        # its endpoints' neighborhoods, and the surrounding physical layer.
        i=torch.arange(count,device=dev)
        face=(i//7)%6;band=i%7
        knots=self.ends.new_tensor([.001,.1,.3,.6,.9,1.1,3.,7.5])*self.delta
        depth=knots[band]+torch.rand(count,device=dev,generator=generator)*(knots[band+1]-knots[band])
        for axis in range(3):
            for side in [0,1]:
                mask=face==2*axis+side
                q[mask,axis]=depth[mask] if side==0 else self.ends[axis]-depth[mask]
        return q

    def rod_pairs(self,pairs,generator):
        dev=self.ends.device;inside=[];outside=[]
        # Equal counts per axis deliberately give rod end caps extra coverage.
        for axis in range(3):
            n=(pairs+2-axis)//3
            fs=self.faces[axis];chosen=fs[torch.randint(len(fs),(n,),device=dev,generator=generator)]
            cell=chosen[:,:3];side=chosen[:,3]
            lo=torch.stack([e[cell[:,j]] for j,e in enumerate(self.edges)],1)
            hi=torch.stack([e[cell[:,j]+1] for j,e in enumerate(self.edges)],1)
            q=lo+(hi-lo)*(.001+.998*torch.rand(n,3,device=dev,generator=generator))
            width=torch.minimum((hi-lo)[:,axis]*.1,torch.full((n,),.3,device=dev))
            d=.001*torch.exp(torch.rand(n,device=dev,generator=generator)*torch.log(width/.001))
            plane=torch.where(side==0,lo[:,axis],hi[:,axis]);sign=2*side-1
            qi=q.clone();qo=q.clone();qi[:,axis]=plane-sign*d;qo[:,axis]=plane+sign*d
            inside.append(qi);outside.append(qo)
        # Each neighboring pair has identical tangential coordinates.
        return torch.stack((torch.cat(inside),torch.cat(outside)),1).reshape(-1,3)

    def surface(self,count,seed):
        """Exact exterior faces, area-weighted; incoming values remain hard zero."""
        if count<6:raise ValueError('At least six surface points required')
        dev=self.ends.device;g=torch.Generator(device=dev).manual_seed(seed)
        areas=torch.stack([self.ends[(j+1)%3]*self.ends[(j+2)%3] for j in range(3)])
        points=[];normals=[];weights=[]
        for face in range(6):
            axis,side=divmod(face,2);n=(count+5-face)//6
            q=(.0001+.9998*torch.rand(n,3,device=dev,generator=g))*self.ends
            q[:,axis]=side*self.ends[axis]
            normal=torch.zeros_like(q);normal[:,axis]=2*side-1
            points.append(q);normals.append(normal)
            weights.append(torch.ones(n,device=dev)*areas[axis]/(2*areas.sum()*n))
        return torch.cat(points),torch.cat(normals),torch.cat(weights)

    def sample(self,boundary_count,rod_pairs,bulk_count,seed):
        if min(boundary_count,rod_pairs,bulk_count)<1:
            raise ValueError('Each physics sampling group must be nonempty')
        g=torch.Generator(device=self.ends.device).manual_seed(seed)
        groups=[self.boundary(boundary_count,g),self.rod_pairs(rod_pairs,g),
                torch.rand(bulk_count,3,device=self.ends.device,generator=g)*self.ends]
        xyz=torch.cat(groups)
        labels=torch.cat([torch.full((len(v),),i,device=xyz.device,dtype=torch.long) for i,v in enumerate(groups)])
        weights=torch.cat([torch.full((len(v),),1./(3*len(v)),device=xyz.device) for v in groups])
        return xyz,labels,weights

    def edge_layers(self,count,seed):
        """Stratify all twelve edges, logarithmic distances in both normals."""
        if count<12:raise ValueError('At least twelve edge-layer points required')
        dev=self.ends.device;g=torch.Generator(device=dev).manual_seed(seed)
        points=[];labels=[];edge=0
        for axes in [(0,1),(0,2),(1,2)]:
            for side1 in [0,1]:
                for side2 in [0,1]:
                    n=(count+11-edge)//12
                    q=(.0001+.9998*torch.rand(n,3,device=dev,generator=g))*self.ends
                    depth=.001*torch.exp(torch.rand(n,2,device=dev,generator=g)*np.log(.75/.001))
                    for j,(axis,side) in enumerate(zip(axes,[side1,side2])):
                        q[:,axis]=depth[:,j] if side==0 else self.ends[axis]-depth[:,j]
                    points.append(q);labels.append(torch.full((n,),edge,device=dev,dtype=torch.long));edge+=1
        xyz=torch.cat(points);lab=torch.cat(labels)
        counts=torch.bincount(lab,minlength=12)
        weights=1./(12*counts[lab].float())
        return xyz,weights


def compute_physics_guidance(t,xyz,weights,pde_weight,ray_weight,symmetry_weight,
                             flux_floor=.05,chunk_size=32,backward=True,positivity_weight=0.,
                             fixed_source=False):
    """fixed_source=True makes the PDE term use the SAME frozen phi_old as
    full_characteristic_loss.full_ray_target.  Otherwise the term penalises the
    intrinsic residual against the CURRENT network flux, whose minimum point is
    generally different from the fixed-source target's and which then drives the
    optimisation away from it (see objective_review_20260919)."""
    if flux_floor<=0 or chunk_size<1:raise ValueError('Positive floor and chunk size required')
    mu=torch.stack((t.mu_x,t.mu_y,t.mu_z),1);aw=t.w/t.w.sum();nang=len(aw)
    stats=xyz.new_zeros(4,dtype=torch.float64)
    for q,pw in zip(xyz.split(chunk_size),weights.split(chunk_size)):
        coords=q.detach().requires_grad_(True)
        pp=coords.repeat_interleave(nang,0);mm=mu.repeat(len(q),1)
        psi=t.model(*pp.unbind(1),*mm.unbind(1)).reshape(-1,nang)
        ids=t.region_idx(*q.unbind(1))
        with torch.no_grad():
            old_field=t._interp_phi_old(*q.unbind(1))
            old=old_field.abs().clamp_min(flux_floor)
            qscale=(t.sigma_t[ids]+t.sigma_s[ids]+t.nu_sigma_f[ids]/t.k_eff)*old/(4*np.pi)
            qscale=qscale.clamp_min(1e-8)
            phi_frozen=old_field.clamp_min(0.) if fixed_source else None
        terms=[psi.sum()*0 for _ in range(4)]
        if pde_weight:
            # Preserve per-direction derivatives by differentiating w.r.t.
            # repeated points, not the original spatial batch.
            stream=angular_streaming(psi,pp,mm,backward)
            phi=phi_frozen if fixed_source else (psi*t.w).sum(1)
            source=(t.sigma_s[ids]+t.nu_sigma_f[ids]/t.k_eff)*phi/(4*np.pi)
            residual=stream+t.sigma_t[ids,None]*psi-source[:,None]
            terms[0]=(pw*((residual/qscale[:,None]).square()*aw).sum(1)).sum()
        if ray_weight:
            target=full_ray_target(t,pp.detach(),mm,getattr(getattr(t,'args',None),'char_order',4)).reshape_as(psi)
            scale=(target.square()*aw).sum(1).sqrt().clamp_min(flux_floor/(4*np.pi))
            terms[1]=(pw*(((psi-target)/scale[:,None]).square()*aw).sum(1)).sum()
        if symmetry_weight:
            # All S4 directions are compared, not just scalar flux.
            for kind in range(3):
                qp,mp=transform_xy(pp,mm,kind,t.x_end)
                other=t.model(*qp.unbind(1),*mp.unbind(1)).reshape_as(psi)
                scale=old/(4*np.pi)
                terms[2]=terms[2]+(pw*(((psi-other)/scale[:,None]).square()*aw).sum(1)).sum()/3
        if positivity_weight:
            terms[3]=(pw*((psi.clamp_max(0)/(old[:,None]/(4*np.pi))).square()*aw).sum(1)).sum()
        value=pde_weight*terms[0]+ray_weight*terms[1]+symmetry_weight*terms[2]+positivity_weight*terms[3]
        if backward:value.backward()
        stats+=torch.stack([v.detach().double() for v in terms])
    return stats


def angular_streaming(psi,repeated_points,directions,create_graph):
    grad=torch.autograd.grad(psi.sum(),repeated_points,create_graph=create_graph,retain_graph=True)[0]
    return (grad*directions).sum(1).reshape_as(psi)


def compute_outflow_guidance(t,xyz,normals,weights,loss_weight=1.,flux_floor=.05,
                             chunk_size=32,backward=True):
    """Match outgoing angular flux AND normal current to frozen-source rays.

    Targets are transport integrals, never reference data or a prescribed
    leakage. Positive normal weights exclude incoming and grazing directions.
    Global area weights must be computed before distributed sharding.
    """
    mu=torch.stack((t.mu_x,t.mu_y,t.mu_z),1);nang=len(t.w)
    stats=xyz.new_zeros(2,dtype=torch.float64)
    for q,normal,pw in zip(xyz.split(chunk_size),normals.split(chunk_size),weights.split(chunk_size)):
        pp=q.repeat_interleave(nang,0);mm=mu.repeat(len(q),1)
        psi=t.model(*pp.unbind(1),*mm.unbind(1)).reshape(-1,nang)
        with torch.no_grad():
            target=full_ray_target(t,pp,mm,getattr(getattr(t,'args',None),'char_order',4)).reshape_as(psi)
            cw=(normal@mu.T).clamp_min(0)*t.w
            aw=cw/cw.sum(1,keepdim=True)
            scale=(target.square()*aw).sum(1).sqrt().clamp_min(flux_floor/(4*np.pi))
            jt=(target*cw).sum(1)
            js=jt.abs().clamp_min(flux_floor*cw.sum(1)/(4*np.pi))
        angular=(pw*((psi-target).square()*aw).sum(1)/scale.square()).sum()
        current=(pw*(((psi*cw).sum(1)-jt)/js).square()).sum()
        if backward:(loss_weight*(angular+current)).backward()
        stats+=torch.stack((angular.detach().double(),current.detach().double()))
    return stats
