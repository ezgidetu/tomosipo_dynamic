from setuptools import setup, find_packages

setup(
    name="tomosipo_dynamic",
    version="0.1.0",
    description="Dynamic extensions for Tomosipo",
    packages=find_packages(include=["tomosipo_dynamic", "tomosipo_dynamic.*"]),
    # tomosipo 0.6.0 calls np.array(..., copy=False), which numpy 2 rejects, so
    # an unbounded numpy resolves to a stack that fails on the first ts.scan().
    # Lift the bound once tomosipo supports numpy 2.
    install_requires=["tomosipo", "torch", "numpy<2"],
)
