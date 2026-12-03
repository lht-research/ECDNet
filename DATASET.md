# ECDNet dataset

The simulation training and validation maps used in the paper are available from Baidu Netdisk.

- Link: https://pan.baidu.com/s/1gmll7ltQU0GiyFakLl2QFw
- Extraction code: ECDN

## Contents

`ECDNet_raw_data.zip` contains the following files under `ECDNet_raw_maps_and_preprocessing_20261203/`:

- `data/raw/train/` contains 23,009 training samples.
- `data/raw/test/` contains 1,149 validation samples.
- `src/process_dataset.py` preprocesses the raw samples.

## Format

Each sample is stored as a `.npz` file. Two arrays are also provided in the demonstration scenes in `data/demo`:

- `full_map` is a float32 array of shape (4, 64, 64). It stores the ground-truth RSSI in dBm for the 2.4, 3.5, 5.2, and 5.8 GHz bands, within the range from −85 to −25 dBm.
- `obstacle_mask` is a uint8 array of shape (64, 64). A value of 1 marks an obstacle cell, and 0 marks a free cell.

The raw samples also include recorded sampling positions and RSSI readings, transmitter information, and scene metadata.

## License

The dataset is licensed under CC BY 4.0. See [LICENSE-DATA](LICENSE-DATA).
