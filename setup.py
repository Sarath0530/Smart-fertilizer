ffrom setuptools import setup, find_packages

setup(
    name="smart_fertilizer",
    version="1.0.0",
    packages=find_packages(include=["backend", "backend.*"]),
    install_requires=[
        "flask",
        "pandas",
        "numpy",
        "scikit-learn",
        "requests",
    ],
    python_requires=">=3.9",
)
