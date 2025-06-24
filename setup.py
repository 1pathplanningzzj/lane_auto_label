from setuptools import setup, find_packages

setup(
    name="lane_auto_label",
    version="0.1.0",
    description="A tool for automatic lane labeling",
    author="chenjiansong",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "opencv-python",
        "pillow",
        "tqdm",
        "onnxruntime-gpu"
    ],
    python_requires=">=3.6",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
