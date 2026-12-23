"""All settings in one place."""
FS = 360                      # samples per second in MIT-BIH
BAND = (0.5, 40.0)            # bandpass, Hz
NOTCH_HZ = 60.0               # MIT-BIH was recorded in the US; use 50 for Indian mains
BEFORE, AFTER = 90, 90        # samples around the R-peak (180 total)
CLASSES = ["N", "S", "V", "F", "Q"]

# MIT-BIH symbol -> AAMI class
AAMI = {s: c for c, symbols in enumerate(["NLRej", "AaJS", "VE", "F", "/fQ"]) for s in symbols}

# Inter-patient split (de Chazal et al., 2004). Paced records 102, 104, 107, 217 are excluded.
DS1_TRAIN = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
             201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2_TEST = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
            213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
