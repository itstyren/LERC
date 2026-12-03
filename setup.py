from setuptools import find_packages, setup

setup(
    name="lerc",
    version="1.0.0",
    description=(
        "Learning with Emergent Reputation and Consequence Reasoning (LERC), "
        "AAAI 2027"
    ),
    author="Tianyu Ren, Xuan Yao, Yujie He, Xiao-Jun Zeng, Fernando P. Santos",
    license="MIT",
    python_requires=">=3.10",
    packages=find_packages(include=["lerc", "lerc.*"]),
    install_requires=[
        "numpy",
        "pandas",
        "gymnasium>=0.29.1,<1.1.0",
        "shimmy[meltingpot]",
        "wandb",
        "supersuit",
        "tensorboard",
        "moviepy",
        "torchinfo",
        "tensorboardX",
        "setproctitle",
    ],
    extras_require={
        "dev": [],
    },
)
