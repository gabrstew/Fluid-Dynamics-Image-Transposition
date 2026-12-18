# Fluid-Dynamics-Image-Transposition

A Python project for generating a fluid-like image morphing animation between two input images using Taichi, JAX, OpenCV, NumPy, and a PyQt5-based visualization.

## Overview

This application simulates a stylized fluid transition between a source image and a target image, then displays the morph in a real-time window. It is designed as a visual experimentation project and can also be used as a starting point for image morphing, fluid simulation, or computational art workflows.

## Features

- Fluid-inspired motion and advection simulation
- Real-time visualization with PyQt5
- Support for custom source and target images
- Generates demo images automatically when no input images are provided
- Built using Python and scientific image-processing libraries
## Requirements

- Python 3.9+
- A desktop environment with GUI support
- Windows, macOS, or Linux

## Quick start

Create and activate a virtual environment:

- Windows/macOS/Linux:

```bash
python -m venv .venv
```

- Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

- Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

- macOS/Linux:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

You can also use:

```bash
python setup.py
```

## Run the app

From the project root:

```bash
python src/fluid_morph.py
```

If no images are supplied, the app creates default sample files named `input.png` and `output.png` automatically.

## Run with custom images

```bash
python src/fluid_morph.py path/to/source.png path/to/target.png
```

Example:

```bash
python src/fluid_morph.py images/source.jpg images/target.jpg
```

## Notes

- The app opens a PyQt5 window and renders the morphing animation in real time.
- Large images may increase processing time and memory usage.
- If dependency installation fails, upgrade pip first:

```bash
python -m pip install --upgrade pip
```

Then reinstall requirements:

```bash
pip install -r requirements.txt
```

## Troubleshooting

### PyQt5 GUI issues

Make sure you are running in a desktop session and not a headless environment.

### Dependency errors

Try reinstalling the requirements in a fresh virtual environment.

### Missing sample images

The script generates them automatically if neither custom image path is provided.

## License

This project does not currently include a license file. If you plan to publish it publicly, consider adding an open-source license such as MIT before distributing the repository.

## Contributing

Contributions are welcome. If you want to improve the simulation, optimize performance, or add better image-processing logic, feel free to open a pull request.
