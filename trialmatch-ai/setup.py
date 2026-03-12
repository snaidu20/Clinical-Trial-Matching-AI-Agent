from setuptools import setup, find_packages

setup(
    name="trialmatch-ai",
    version="1.0.0",
    description="ML and AI Agent System for Clinical Trial Matching",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "sentence-transformers>=2.2.2",
        "faiss-cpu>=1.7.4",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.4.0",
        "streamlit>=1.28.0",
        "requests>=2.31.0",
        "matplotlib>=3.7.0",
        "shap>=0.43.0",
    ],
    extras_require={
        "dev": ["jupyter", "pytest", "black", "isort"],
        "full": ["xgboost>=2.0.0", "torch>=2.0.0", "transformers>=4.35.0", "spacy>=3.6.0"],
    },
)
