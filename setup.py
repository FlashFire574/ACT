from setuptools import setup, find_packages

setup(
    name="act",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "torch",
        "torchvision",
        "pyquaternion",
        "pyyaml",
        "rospkg",
        "pexpect",
        "mujoco==2.3.7",
        "dm_control==1.0.14",
        "opencv-python",
        "matplotlib",
        "einops",
        "packaging",
        "h5py",
        "ipython",
    ],
)
