# Sightline credits

The webcam tracking in Sightline depends on models that other people trained and shared. Thank you to the authors and maintainers who made this possible.

## The three gaze models

Two models look at the whole face. A third looks at each eye separately. The [Mac app](Sources/SightlineCore/CoreMLGazeRunner.swift) runs Core ML versions. The [Windows and Linux app](desktop/models/manifest.json) uses ONNX versions of the same three models.

| Sightline model | What it looks at | Original work |
| --- | --- | --- |
| `SightlineGazeTR` | The full face | **Yihua Cheng and Feng Lu** · [GazeTR-Hybrid](https://github.com/yihuacheng/GazeTR) · [Gaze Estimation using Transformer](https://arxiv.org/abs/2105.14424), ICPR 2022 |
| `SightlineLaptopGaze` | The full face at laptop viewing distances | **[hysts](https://github.com/hysts)** · [ptgaze model trained on MPIIFaceGaze](https://huggingface.co/hysts/ptgaze-mpiifacegaze-resnet-simple) |
| `SightlineEyeGaze` | A close-up of each eye | **[hysts](https://github.com/hysts)** · [ptgaze model trained on MPIIGaze](https://huggingface.co/hysts/ptgaze-mpiigaze-resnet-preact) |

**GazeTR.** Sightline [converts the ETH-XGaze checkpoint](tools/model_convert/convert_gazetr.py) and averages predictions from the original image and a mirrored copy. The [GazeTR repository](https://github.com/yihuacheng/GazeTR#license) lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for its code. The converted GazeTR-Hybrid weights are included with permission for this public repository and free, noncommercial Sightline builds.

**ptgaze.** [hysts](https://github.com/hysts) published the [training code](https://github.com/hysts/pytorch_mpiigaze), the [ptgaze demo](https://github.com/hysts/pytorch_mpiigaze_demo) and both sets of trained weights. Sightline’s [Core ML](tools/model_convert/convert_laptop_gaze.py) and [ONNX](tools/model_convert/convert_onnx.py) converters use those weights. Both projects share the same [MIT notice](docs/notices/ptgaze.txt).

## Earlier Mac model

**[Yakhyokhuja Valikhujaev](https://github.com/yakhyo)** published the MobileOne-S0 gaze model in [MobileGaze](https://github.com/yakhyo/gaze-estimation) ([citation](https://doi.org/10.5281/zenodo.14257640)). Sightline includes the [converted model](tools/model_convert/convert_mobileone.py) as `SightlineGaze` and a copy of the [MobileOne implementation](tools/model_convert/mobileone.py). This older model is separate from the three above. [MIT notice](docs/notices/MobileGaze.txt)

The underlying [MobileOne architecture](https://github.com/apple-aiml-research/ml-mobileone) is the work of **Pavan Kumar Anasosalu Vasu, James Gabriel, Jeff Zhu, Oncel Tuzel and Anurag Ranjan** at Apple. See the [paper](https://arxiv.org/abs/2206.04040), [Apple license](docs/notices/MobileOne.txt) and [Apple’s acknowledgements, including the RepVGG authors](docs/notices/MobileOne-acknowledgements.txt).

MobileGaze also credits [L2CS-Net](https://github.com/Ahmednull/L2CS-Net) by [Ahmed A. Abdelrahman, Thorsten Hempel, Aly Khalifa and Ayoub Al-Hamadi](https://arxiv.org/abs/2203.03339).

## Datasets behind the models

- **Xucong Zhang, Yusuke Sugano, Mario Fritz and Andreas Bulling** created [MPIIGaze](https://arxiv.org/abs/1711.09017) and the [full-face work behind MPIIFaceGaze](https://arxiv.org/abs/1611.08860).
- **Xucong Zhang, Seonwook Park, Thabo Beeler, Derek Bradley, Siyu Tang and Otmar Hilliges** created [ETH-XGaze](https://arxiv.org/abs/2007.15837), used to train the GazeTR-Hybrid checkpoint.
- **Petr Kellnhofer, Adrià Recasens, Simon Stent, Wojciech Matusik and Antonio Torralba** created [Gaze360](https://arxiv.org/abs/1910.10088), used to train the MobileGaze model.

The links above identify training data used by the model authors. Please check the original projects’ terms for the specific code, weights or datasets you plan to use.

## Research that shaped Sightline

| What Sightline does | Research |
| --- | --- |
| Adjusts for the camera angle | [Data normalization](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/revisiting-data-normalization-for-appearance-based-gaze-estimation/) by Xucong Zhang, Yusuke Sugano and Andreas Bulling |
| Estimates the center of each eye | [Eye center localization](https://doi.org/10.5220/0003326101250130) by Fabian Timm and Erhardt Barth |
| Uses screen reflections in the eyes | [HiFiGaze](https://arxiv.org/abs/2603.19588) by Taejun Kim, Vimal Mollyn, Riku Arakawa and Chris Harrison |
| Maps a 3D gaze direction onto a flat screen | [3D Prior is All You Need](https://arxiv.org/abs/2502.04074) by Yihua Cheng, Hengfei Wang, Zhongqun Zhang, Yang Yue, Bo Eun Kim, Feng Lu and Hyung Jin Chang |
| Updates calibration as you use your computer | [MAC-Gaze](https://arxiv.org/abs/2505.22769) by Yaxiong Lei, Mingyue Zhao, Yuheng Wang, Shijing He, Yusuke Sugano, Mohamed Khamis and Juan Ye |
| Corrects drift between lines of text | [Vertical drift correction](https://doi.org/10.3758/s13428-021-01554-0) by Jon W. Carr, Valentina N. Pescuma, Michele Furlan, Maria Ktori and Davide Crepaldi |
| Combines gaze with manual pointing | [MAGIC pointing](https://research.google/pubs/manual-and-gaze-input-cascaded-magic-pointing/) by Shumin Zhai, Carlos H. Morimoto and Steven Ihde |

## Software and tooling

Thank you to the developers and maintainers of the following projects.

- **Windows and Linux tracking** uses Google’s [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), Microsoft’s [ONNX Runtime](https://github.com/microsoft/onnxruntime), [OpenCV](https://github.com/opencv/opencv) and [NumPy](https://github.com/numpy/numpy).
- **Desktop interface, screen access and input** use [Qt for Python / PySide6](https://doc.qt.io/qtforpython-6/), [MSS](https://github.com/BoboTiG/python-mss), [Pillow](https://github.com/python-pillow/Pillow), [websockets](https://github.com/python-websockets/websockets), [comtypes](https://github.com/enthought/comtypes), [pynput](https://github.com/moses-palmer/pynput), [PyGObject](https://pygobject.gnome.org/) and [AT-SPI2](https://gitlab.gnome.org/GNOME/at-spi2-core). See the [desktop dependencies](desktop/pyproject.toml).
- **Model conversion** uses [PyTorch](https://github.com/pytorch/pytorch), [Torchvision](https://github.com/pytorch/vision), Apple’s [Core ML Tools](https://github.com/apple/coremltools), Hugging Face’s [Safetensors](https://github.com/safetensors/safetensors) and [ONNX](https://github.com/onnx/onnx).
- **Packaging and testing** use [setuptools](https://github.com/pypa/setuptools), [PyInstaller](https://github.com/pyinstaller/pyinstaller) and [pytest](https://github.com/pytest-dev/pytest).
