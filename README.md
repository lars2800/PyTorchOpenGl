
# PyTorch OpenGl

PyTorch OpenGl is a custom c++ OpenGl backend implementation for PyTorch
Operations run on the GPU via OpenGl 4.5+, I wrote this because my GPU doesn't have great support for PyTorch,
but because OpenGl can run on basicly any GPU so can PyTorch with this backend!




## Run Locally
( Use linux equivelant commands where needed )

Clone the project

```bash
  git clone https://github.com/lars2800/PyTorchOpenGl.git
```

Go to the project directory

```bash
  cd PyTorchOpenGl
```

Create a venv

```bash
  python -m venv .venv
```

Activate venv

```bash
  .venv\Scripts\activate
```


Build ( requires basic c++ build dependecies suh as Cmake, a c++ compiler, git.. )

```bash
  (.venv) pip install -e .
```

Recursive builds ( you don't have to reinstall dependecies )

```bash
  (.venv) pip install -e . --no-build-isolation
```


## Usage

```python
import torch
import torch_opengl # Automaticly runs code on import ( even if it says unused )

# Any PyTorch code using supported operaters, you might have to move from and to the GPU/CPU
```

## Tests

```bash
  .venv\Scripts\activate\
```

```bash
  (.venv) python tests/test.py
```

## Acknowledgements

Not evrything has been implemented yet : ( , PyTorch is very big libary with a lot of operations.
The goal is to get SD1.5 (fp16) to run fully on the GPU using the custom backend with automatic CPU-offloading.
I have only tested on my rx6600 on windows 11, your milleage may very with other GPUs.
