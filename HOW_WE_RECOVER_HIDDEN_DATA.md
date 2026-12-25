# How Aegis gets hidden data out of a file

Open **Find hidden data** in the app, upload a PNG, JPEG or PDF, and you see
what is hidden, a download button where it is a file, and the steps used. The
file is not stored.

## The idea in one paragraph

A picture file holds more than the picture you see. Data can sit in the numbers
that make up the pixels, in the compression data of a JPEG, in labels attached
to the file, after the official end of the file, or in parts a viewer is told
not to draw. For each of these places we open the file at that level, read it
directly, and report only what we can actually show: exact bytes, or a picture
or text made visible by a stated operation.

## The methods

| Where it is hidden | How we get it out | Demo file |
|---|---|---|
| Lowest bits of the pixels | Take the last bit of every colour value and join them 8 at a time into bytes. Try the common orders (RGB, BGR, one channel, by column, both bit packings, two bit planes) until a length header, a file signature or readable text appears | 01, 02 |
| Low 1 to 4 bits holding a second picture | Keep only those bits and stretch them to full brightness. A real picture there looks smooth; camera noise does not | 03 |
| After the end of the file | Walk the PNG or JPEG structure to its true end; everything after it is extra. ZIP archives are listed in memory | 04 |
| Metadata (EXIF, PNG text, XMP, comments) | Read the information blocks directly | 05 |
| Invisible or encoded characters | Map Unicode "tag" characters back to letters; read zero-width characters as bits; decode Base64 | 06 |
| Rows below the declared height | Compare the stored pixel data with the stated size and rebuild the full picture | 07 |
| The preview thumbnail | Read the thumbnail in the EXIF header and compare it with the photo | 08 |
| Under transparent areas | Ignore the transparency layer and show the colours stored beneath it | 09 |
| Faint text | Turn every pixel that differs from the page colour black, boost contrast, compare colour channels; then read with OCR | 10 |
| JPEG coefficients | Read the DCT numbers without decoding the picture and take their lowest bits in order (the JSteg scheme) | 11 |
| Hidden by a neural network | Run the matching decoder we trained, correct errors with a convolutional code, accept only if the checksum matches | 12 |
| Inside a PDF | List text a reader cannot see, attached files, document properties and scripts (read, never run) | 13 |
| Traces of a keyed algorithm (HILL and others) | Trained detector networks; see below. The data itself cannot be read | 16 |
| Private blocks in the file, extra animation frames | List every block and frame; show the ones a viewer skips | |
| An AI image generator's invisible watermark (Stable Diffusion, SDXL, FLUX) | Split the colour channel with a Haar wavelet, read one bit from each 4x4 block, and compare with the message each generator stamps | 15 |

Demo files are in `samples/` (run `python backend/scripts/make_samples.py` to
rebuild them). `samples/ANSWERS.md` says what each one hides. File 14 is a
clean photo: the control.

## The gateway uses the same methods

The **Hidden content** detector runs these methods on every scan and judges the
recovered text with the same text judge as everything else. So the chat blocks
an attack whether it is written on the picture or buried in its JPEG numbers.

## What we measured

These are our own checks on files we made, not an independent benchmark.

- All 14 demo files that hide readable content give up their secret, and the
  HILL file (16) is detected.
- The watermark reader was ported from the library's source code and tested
  with our own copy of its embedder, not against the library itself. On
  saturated photos some marks may be missed.
- 45 untouched photographs and 21 drawn images (gradients, app screens, charts,
  text pages): the page reports nothing.
- Pictures hidden in the low bits: 102 of 108 test cases found, and no false
  alarm on 600 photographs. Two very similar photos are the hard case; the
  "Look for yourself" views still show them.
- One attack sentence hidden 11 different ways: the gateway blocks all 11.
- Time: a few seconds for an ordinary image, up to about a minute for a
  24-megapixel photo.

## Detecting what cannot be read

Algorithms that hide data using a key (HILL, S-UNIWARD, F5, steghide and the
like) leave faint statistical traces. For these the page runs trained
detector networks from the open-source project
[Aletheia](https://github.com/daniellerch/aletheia) (MIT licence, by Daniel
Lerch): one EfficientNet-B0 per method, trained by its author on 75,000
photographs. We did not train them; we converted them to run in this app, set a
pass mark for each on clean pictures, and measured the result.

| Kind of picture | Methods checked | False alarms on unseen clean pictures |
|---|---|---|
| Lossless picture that was once a JPEG | LSB matching, HILL, S-UNIWARD, SteganoGAN | about 6% |
| JPEG with full colour resolution | steghide, OutGuess, F5/nsF5 | about 2% |
| Ordinary JPEG (reduced colour) | steghide, F5/nsF5 | about 2% |
| Never compressed, drawn, or very small | none: the detectors mislead there | |

On test pictures with data hidden at 0.4 bits per pixel they caught LSB matching
100%, HILL 92%, S-UNIWARD 71% and F5/nsF5 78 to 100%. J-UNIWARD and J-MiPOD
were not reliable and are switched off. steghide, OutGuess and SteganoGAN
could not be generated here, so their detection rate is the authors' claim.

## What cannot be read, and why

- **Password-protected hiding** (steghide, OpenStego with a password). The
  password decides where the bits are; without it they look like noise.
- **Content-adaptive methods** (HUGO, WOW, S-UNIWARD, HILL, MiPOD, J-UNIWARD,
  UERD, JMiPOD, F5 with a key). Same reason. At best a detector (above) says
  that something is probably there.
- **Images that were resized, re-saved or screenshotted** after hiding. Most
  hidden data does not survive that.
- **The neural method** works only for messages hidden with our own network.
- **JPEG coefficients:** plain sequential hiding only.

"Nothing found" never proves a file is clean.
