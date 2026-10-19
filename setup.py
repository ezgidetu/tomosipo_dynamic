from setuptools import setup, find_packages

setup(
    name="tomosipo_dynamic",
    version="0.1.0",
    description="Dynamic extensions for Tomosipo",
    packages=find_packages(include=["tomosipo_dynamic", "tomosipo_dynamic.*"]),
    # tomosipo 0.7.0 is the first numpy 2 compatible release. It is a git tag
    # only, not on PyPI or conda, so install it from
    # git+https://github.com/ahendriksen/tomosipo.git@v0.7.0 first.
    # numpy stays below 2 because torch 2.0.1 is built against numpy 1.x.
    install_requires=["tomosipo>=0.7.0", "torch", "numpy<2"],
)
