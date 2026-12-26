"""Optimize raw coordinate skip weights in local, centred coordinates.

The forward model and stored checkpoints retain the original parameterization.
For raw inputs x, u=s*(x-c): W_u=W_x/s, b_u=b_x+W_x*c.
The chain rule gives g_Wu=s*(g_Wx-g_b*c). Fourier features are unchanged.
"""
import torch


class LocalCoordinateTransform:
    def __init__(self, groups, scaled_parameters=None, parameter_scale=1.):
        # Each group: same-width first Linear layers, normalized node centres,
        # and positive coordinate scales (last six columns are raw inputs).
        self.groups=groups
        self.scaled_parameters=scaled_parameters or []
        self.parameter_scale=parameter_scale
        self.is_local=False

    @classmethod
    def from_model(cls,model,scale_multiplier=1.,polynomial_scale=1.):
        axes=[getattr(model,'nodes_'+ax+'_tensor') for ax in 'xyz']
        centres=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
        ends=centres.new_tensor([model.x_end,model.y_end,model.z_end])
        pitch=torch.stack([torch.diff(v).min() for v in axes])
        centre6=torch.cat((centres/ends,torch.zeros_like(centres)),1)
        scale6=torch.cat((ends/pitch*scale_multiplier,torch.ones_like(ends))).expand(len(centres),-1)
        groups=[]
        for ids in model._arch_groups:
            trainable=[i for i in ids if model.node_nets[i].backbone[0].weight.requires_grad]
            if trainable:
                groups.append(([model.node_nets[i].backbone[0] for i in trainable],centre6[trainable],scale6[trainable]))
        extra=[net.poly_weight for net in model.node_nets
               if getattr(net,'local_polynomial',False) and net.poly_weight.requires_grad]
        return cls(groups,extra,polynomial_scale)

    @torch.no_grad()
    def to_local(self,transform_grad=True):
        if self.is_local:raise RuntimeError('Already in local optimizer coordinates')
        if transform_grad and any(l.weight.grad is None or l.bias.grad is None for layers,_,_ in self.groups for l in layers):
            raise RuntimeError('Local coordinate transform requires connected first-layer gradients')
        if transform_grad and any(p.grad is None for p in self.scaled_parameters):
            raise RuntimeError('Polynomial transform requires connected gradients')
        for layers,c,s in self.groups:
            weights=[l.weight for l in layers];biases=[l.bias for l in layers]
            W=torch.stack(weights);b=torch.stack(biases)
            b=b+(W[:,:,-6:]*c[:,None,:]).sum(-1)
            W[:,:,-6:]/=s[:,None,:]
            # Full contiguous tensors permit fused foreach copies; sliced
            # parameter views otherwise dispatch thousands of tiny kernels.
            torch._foreach_copy_(weights,list(W.unbind(0)))
            torch._foreach_copy_(biases,list(b.unbind(0)))
            if transform_grad:
                grads=[l.weight.grad for l in layers]
                gW=torch.stack(grads);gb=torch.stack([l.bias.grad for l in layers])
                gW[:,:,-6:]=s[:,None,:]*(gW[:,:,-6:]-gb[:,:,None]*c[:,None,:])
                torch._foreach_copy_(grads,list(gW.unbind(0)))
        if self.scaled_parameters:
            torch._foreach_div_(self.scaled_parameters,self.parameter_scale)
            if transform_grad:torch._foreach_mul_([p.grad for p in self.scaled_parameters],self.parameter_scale)
        self.is_local=True

    @torch.no_grad()
    def to_global(self):
        if not self.is_local:raise RuntimeError('Already in global forward coordinates')
        for layers,c,s in self.groups:
            weights=[l.weight for l in layers];biases=[l.bias for l in layers]
            W=torch.stack(weights);b=torch.stack(biases)
            W[:,:,-6:]*=s[:,None,:]
            torch._foreach_copy_(weights,list(W.unbind(0)))
            torch._foreach_copy_(biases,list((b-(W[:,:,-6:]*c[:,None,:]).sum(-1)).unbind(0)))
        if self.scaled_parameters:torch._foreach_mul_(self.scaled_parameters,self.parameter_scale)
        self.is_local=False
