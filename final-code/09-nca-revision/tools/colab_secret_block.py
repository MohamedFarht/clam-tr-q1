"""colab_secret_block.py -- the Colab-Secrets block of the revision notebooks: it reads the Hugging Face token
from a Colab secret named HF_TOKEN. make_nb_r2_02.py checks that the setup cell of R2_02 contains these
lines exactly once, verbatim."""

B_ORIG = [
    "try:",
    "    from google.colab import userdata",
    "    HF_TOKEN = userdata.get('HF_TOKEN')          # Colab Secrets; never printed, never written to any file",
    "except Exception as _e:",
    "    HF_TOKEN = None",
    "    print('Colab Secrets error:', type(_e).__name__)",
]
