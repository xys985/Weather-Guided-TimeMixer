# Third-party notices

This inventory identifies upstream implementations with matching source code.
It does not set a license for original contributions, datasets or model weights.

## Apache License 2.0

The following projects share the [Apache 2.0 license text](LICENSE-Apache-2.0.txt).
Their respective authors retain their rights. Modified files carry change notices.

* [TimeMixer](https://github.com/kwuking/TimeMixer), models/TimeMixer.py:
  test_model/TimeMixer.py shares the multiscale backbone and adds conditional
  scale weighting and weather residual calibration. See also Time-Series-Library below.
* [FITS](https://github.com/VEWOXIC/FITS), models/FITS.py:
  test_model/FITS.py, test_model/FITS_copy.py and test_model/FITS_WRC.py
  adapt the frequency interpolation model and its input and output interfaces.
* [CfC](https://github.com/raminmh/CfC), torch_cfc.py:
  test_model/CFC.py adapts the continuous-time recurrent model for forecasting.

## MIT licenses

* [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
  — [copyright and permission notice](LICENSE-MIT-Time-Series-Library.txt).
  Corresponding files include the modules in layers/, utils/masking.py, and the
  DLinear, iTransformer, PatchTST, PatchTST_WRC, TimeMixer, TimesNet, TimeXer and
  TSMixer implementations in test_model/.
* [MTGNN](https://github.com/nnzhan/MTGNN)
  — [copyright and permission notice](LICENSE-MIT-MTGNN.txt).
  Corresponding components include layer.py, net.py, trainer.py, util.py and
  parts of the training pipeline.
