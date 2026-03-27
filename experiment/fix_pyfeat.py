
import sys
import torchvision.io
# Mock read_video if it's missing
if not hasattr(torchvision.io, 'read_video'):
    torchvision.io.read_video = lambda *args, **kwargs: (None, None, None)

import scipy.integrate
# Simpson's rule name change
if not hasattr(scipy.integrate, 'simps'):
    from scipy.integrate import simpson
    scipy.integrate.simps = simpson

# Other mocks if needed
try:
    from feat import Detector
    print("Detector imported successfully with monkeypatching")
except Exception as e:
    print(f"Failed to import Detector even with monkeypatching: {e}")
    sys.exit(1)
