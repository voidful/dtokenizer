from setuptools import setup, find_packages

with open('requirements.txt') as f:
    required = f.read().splitlines()

setup(
    name='dtokenizer',
    version='0.0.6',
    description='Discrete audio units with HuBERT and EnCodec',
    url='https://github.com/voidful/dtokenizer',
    author='Voidful',
    author_email='voidful.stack@gmail.com',
    long_description=open("README.md", encoding="utf8").read(),
    long_description_content_type="text/markdown",
    classifiers=[
        'Development Status :: 4 - Beta',
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python"
    ],
    license="MIT",
    keywords='tokenizer',
    packages=find_packages(),
    python_requires=">=3.10",
    extras_require={"audio": required},
    zip_safe=False,
)
