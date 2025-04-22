import tomosipo as ts
import warnings
from tomosipo.Operator import BackprojectionOperator

try:
    import torch
except ModuleNotFoundError:
    warnings.warn(
        "\n------------------------------------------------------------\n\n"
        "Cannot import torch package. \n"
        "Please make sure to install torch. \n"
        "You can install torch using: \n\n"
        " > conda install pytorch -c pytorch \n"
        "\n------------------------------------------------------------\n\n"
    )
    raise

from torch.autograd import Function
import itertools


class OperatorFunction(Function):
    @staticmethod
    def forward(ctx, input, operator, num_extra_dims=0, is_2d=False):
        # Detach from autograd graph and store needed metadata
        #ctx.save_for_backward(input.detach())
        ctx.operator = operator
        ctx.extra_dims = input.size()[:num_extra_dims]
        ctx.is_2d = is_2d

        expected_ndim = (2 if is_2d else 3) + num_extra_dims
        assert (input.ndim == expected_ndim), (
            f"Expected {expected_ndim} dimensions, got {input.ndim}."
        )

        output = input.new_empty(ctx.extra_dims + operator.range_shape, dtype=torch.float32)

        if is_2d:
            input = input.unsqueeze(-3)

        if len(ctx.extra_dims) == 0:
            operator(input, out=output)
        else:
            for subspace in itertools.product(*[range(dim) for dim in ctx.extra_dims]):
                operator(input[subspace], out=output[subspace])

        if is_2d:
            output = output.squeeze(-3)

        return output

    @staticmethod
    def backward(ctx, grad_output):
        #input_detached, = ctx.saved_tensors
        operator = ctx.operator
        extra_dims = ctx.extra_dims
        is_2d = ctx.is_2d

        grad_input = grad_output.new_empty(extra_dims + operator.domain_shape, dtype=torch.float32)

        if is_2d:
            grad_output = grad_output.unsqueeze(-3)

        if len(extra_dims) == 0:
            operator.T(grad_output, out=grad_input)
        else:
            for subspace in itertools.product(*[range(dim) for dim in extra_dims]):
                operator.T(grad_output[subspace], out=grad_input[subspace])

        if is_2d:
            grad_input = grad_input.squeeze(-3)

        return grad_input, None, None, None


def to_autograd(operator, num_extra_dims=0, is_2d=False):
    def f(x):
        return OperatorFunction.apply(x, operator, num_extra_dims, is_2d)
    return f


class AutogradOperator:
    def __init__(self, operator, num_extra_dims=0, is_2d=False):
        if operator.additive:
            raise ValueError("Additive operators are not supported")

        self.operator = operator
        self._fp_op = to_autograd(operator, num_extra_dims, is_2d)
        self._transpose = BackprojectionOperator(self)

    def _fp(self, volume, out=None):
        if out is None:
            return self._fp_op(volume)
        else:
            out[...] = self._fp_op(volume)
            return out

    def _bp(self, projection, out=None):
        return self.T(projection, out)

    def __call__(self, volume, out=None):
        return self._fp(volume, out)

    def transpose(self):
        return self._transpose

    @property
    def T(self):
        return self.transpose()

    @property
    def astra_compat_vg(self):
        return self.operator.astra_compat_vg

    @property
    def astra_compat_pg(self):
        return self.operator.astra_compat_pg

    @property
    def domain(self):
        return self.operator.domain

    @property
    def range(self):
        return self.operator.range

    @property
    def domain_shape(self):
        return self.operator.domain_shape

    @property
    def range_shape(self):
        return self.operator.range_shape


def autograd_operator(volume_geometry, projection_geometry,
                      voxel_supersampling=1, detector_supersampling=1,
                      num_extra_dims=0, is_2d=False):
    op = ts.operator(
        volume_geometry=volume_geometry,
        projection_geometry=projection_geometry,
        voxel_supersampling=voxel_supersampling,
        detector_supersampling=detector_supersampling
    )
    return AutogradOperator(
        operator=op,
        num_extra_dims=num_extra_dims,
        is_2d=is_2d
    )


class AutogradDynamicOperator:
    def __init__(self, dynamic_operator, num_extra_dims=2, is_2d=False):
        self._dynamic_operator = dynamic_operator
        self._num_extra_dims = num_extra_dims
        self._is_2d = is_2d

    def __getitem__(self, k):
        Ak = self._dynamic_operator[k]  # Generate A_k from base operator
        return AutogradOperator(Ak, num_extra_dims=self._num_extra_dims, is_2d=self._is_2d)

    def __len__(self):
        return len(self._dynamic_operator)

    @property
    def T(self):
        raise NotImplementedError("Transpose of AutogradDynamicOperator not implemented (define per-frame).")

    @property
    def range_shape(self):
        return self._dynamic_operator.range_shape

    @property
    def domain_shape(self):
        return self._dynamic_operator.domain_shape
