from setuptools import setup, find_packages

setup(
    name="tomosipo_dynamic",
    version="0.1.0",
    description="Dynamic extensions for Tomosipo",
    packages=find_packages(),
    install_requires=["tomosipo", "torch", "numpy"],
)
