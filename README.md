# tomosipo_dynamic

Tomosipo_Dynamic is an extension to [Tomosipo](https://github.com/ahendriksen/tomosipo), which is a pythonic wrapper for the ASTRA-toolbox.

This library aims at 

- providing an easy-to-use API for dynamic tomography problems with or without explicit (parameterized) motion model,
- seamless integration with deep learning framework [PyTorch](https://pytorch.org),
- efficient handling of time-series of operators.

The [tsd_algorithms](https://github.com/ezdetum/tsd_algorithms) library contains examples of reconstruction algorithms using Tomosipo_Dynamic.

[motion_operator_support.py] defines an extensible [MotionOperator] class,  including an example backend based on [ImWIP](https://github.com/RendersJens/ImWIP) backend, for integrating explicit motion models.

All codes are adapted versions of https://github.com/ahendriksen/tomosipo.