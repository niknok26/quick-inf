This app can run Kokoro, an 82M-parameter text-to-speech model by hexgrad
(https://huggingface.co/hexgrad/Kokoro-82M), under the Apache License 2.0.
The ONNX conversion it loads is onnx-community/Kokoro-82M-v1.0-ONNX at revision
1939ad2a8e416c0acfeecc08a694d14ef25f2231, under the same licence.

The licence text is at ../../LICENSE-Apache-2.0.

Kokoro v1.0's training set includes audio under Creative Commons Attribution
licences. Those licences require the credits below when the model is
redistributed:

  - Koniwa "tnc" (https://github.com/koniwa/koniwa), CC BY 3.0
    (https://creativecommons.org/licenses/by/3.0/deed.ja), under one hour.
  - SIWIS, University of Edinburgh (https://datashare.ed.ac.uk/handle/10283/2353),
    CC BY 4.0, about eleven hours.

Source of these figures: the model card's training-data table,
https://huggingface.co/hexgrad/Kokoro-82M/blob/main/README.md
