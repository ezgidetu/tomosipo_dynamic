import numpy as np

def motion(
    *, im_shape, motion_type="affine", num_dynamic_states=1, is_periodic=False, num_cycles=1, **motion_params
):
    """
    Create a motion geometry object.

    Parameters
    ----------
    im_shape : tuple
        Shape of the image (height, width).
    motion_type : str, optional
        Type of motion, either "affine" or "deformation", default is "affine".
    num_dynamic_states : int, optional
        Number of dynamic states in the motion, default is 1.
    is_periodic : bool, optional
        Whether the motion is periodic, default is False.
    num_cycles : int, optional
        Number of cycles if the motion is periodic, default is 1.
    motion_params : dict
        Additional parameters for the geometric transforms.

    Returns
    -------
    MotionGeometry
        An instance of the MotionGeometry class.
    """
    if not is_periodic and num_cycles != 1:
        raise ValueError("num_cycles must be 1 when is_periodic is False.")
        
    return MotionGeometry(
        im_shape=im_shape,
        motion_type=motion_type,
        num_dynamic_states=num_dynamic_states,
        is_periodic=is_periodic,
        num_cycles=num_cycles,
        **motion_params
    )

class MotionGeometry:
    """
    A parametrized motion geometry managing motion parameters.
    """
    def __init__(
        self,
        im_shape,
        motion_type="affine",
        num_dynamic_states=1,
        is_periodic=False,
        num_cycles=1,
        **motion_params
    ):
        """
        Create a motion geometry object.

        Parameters
        ----------
        im_shape : tuple
            Shape of the image (height, width).
        motion_type : str
            Type of motion, either "affine" or "deformation".
        num_dynamic_states : int
            Number of dynamic states in the motion.
        is_periodic : bool
            Whether the motion is periodic, default is False.
        num_cycles : int
            Number of cycles if the motion is periodic, default is 1.
        motion_params : dict
            Additional parameters for the geometric transforms.

        Raises
        ------
        ValueError
            If the `motion_type` is invalid.
        """
        self._im_shape = im_shape
        self._motion_type = motion_type.lower()
        self._num_dynamic_states = num_dynamic_states
        self._is_periodic = is_periodic
        self._num_cycles = num_cycles 
        self._motion_parameters_dict = {}

        if self._motion_type not in ["affine", "deformation"]:
            raise ValueError(f"Invalid motion_type: {self._motion_type}. Must be 'affine' or 'deformation'.")

        # Populate motion parameters dictionary based on provided parameters
        for state_id in range(num_dynamic_states):
            state_params = {}
            for key, value in motion_params.items():
                if state_id == 0:
                    state_params[key] = None
                elif isinstance(value, (list, np.ndarray)):
                    idx = state_id - 1
                    state_params[key] = value[idx] if idx < len(value) else value[-1]
                else:
                    state_params[key] = value
            self._motion_parameters_dict[state_id] = state_params

    def __repr__(self):
        """
        Create a string representation of the MotionGeometry object, showing the
        motion parameters for each state.
        """
        motions_repr = ",\n".join(
            f"  State {state_id}: {repr(params)}"
            for state_id, params in sorted(self._motion_parameters_dict.items())
        )
        return (
            f"MotionGeometry(im_shape={self._im_shape}, motion_type={self._motion_type}, "
            f"num_dynamic_states={self._num_dynamic_states}, is_periodic={self._is_periodic}, "
            f"num_cycles={self._num_cycles},\n{motions_repr}\n)"
        )

    def __eq__(self, other):
        """
        Compare this MotionGeometry object with another for equality.

        Parameters
        ----------
        other : object
            The object to compare against.

        Returns
        -------
        bool
            True if the objects are equivalent, False otherwise.
        """
        if not isinstance(other, MotionGeometry):
            return False

        return (
            self._im_shape == other._im_shape
            and self._motion_type == other._motion_type
            and self._num_dynamic_states == other._num_dynamic_states
            and self._is_periodic == other._is_periodic
            and self._num_cycles == other._num_cycles
            and self._motion_parameters_dict == other._motion_parameters_dict
        )
    
    @property
    def im_shape(self):
        return self._im_shape

    @property
    def motion_type(self):
        return self._motion_type

    @property
    def num_dynamic_states(self):
        return self._num_dynamic_states

    @property
    def is_periodic(self):
        return self._is_periodic

    @property
    def num_cycles(self):
        return self._num_cycles

    @property
    def motion_parameters_dict(self):
        return self._motion_parameters_dict.copy()
