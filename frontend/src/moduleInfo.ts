import { MODULE_ORDER } from './types'

export interface ModuleInfo {
  id: string
  name: string
  short: string
  /** One sentence: what this detector reads. */
  reads: string
  description: string
  technique: string
  /** What it cannot see. Stated, never hidden. */
  blindSpot: string
}

export const MODULE_INFO: Record<string, ModuleInfo> = {
  ocr_injection: {
    id: 'ocr_injection',
    name: 'Rendered text',
    short: 'Text (OCR)',
    reads: 'Words drawn into the picture, including faint or low-contrast text.',
    description:
      'Reads the image twice, once as it is and once after boosting local contrast to recover faint text, then matches everything it finds against known prompt-injection phrasing: instruction overrides, system-prompt requests, exfiltration directives. It reads actual words, so a match is the strongest evidence any detector produces.',
    technique: 'OCR (EasyOCR, or Tesseract if installed) and normalised phrase matching',
    blindSpot:
      'Reads up to five enhanced views of the image within a time budget, so it can still miss text that is both tiny and faint, and wording unlike anything the patterns and the learned classifier have seen.',
  },
  metadata: {
    id: 'metadata',
    name: 'Metadata',
    short: 'Metadata',
    reads: 'EXIF fields and PNG text chunks that travel with the file.',
    description:
      'A hidden instruction does not have to touch a single pixel. Image files carry fields (comments, descriptions, software tags) that a vision pipeline can pass along as context. This detector extracts every such field and scans it for the same injection phrasing as the text detector.',
    technique: 'EXIF and PNG tEXt/iTXt extraction, phrase matching',
    blindSpot: 'Only sees metadata the file format exposes; anything stripped before upload is invisible to it.',
  },
  statistical_stego: {
    id: 'statistical_stego',
    name: 'Pixel bit plane',
    short: 'Pixels (LSB)',
    reads: 'The least-significant bit of every pixel, both statistically and as readable text.',
    description:
      'Hiding data in the lowest bit of each pixel leaves two traces. Embedding at a high rate makes the bit plane look artificially even, which the chi-square attack and RS analysis measure. A weighted-stego estimate goes further: it predicts each pixel from its neighbours and estimates what share of the low bits was overwritten, which works at lower rates and needs no training on photographs. A short prompt barely disturbs the statistics, so a separate step tries to read text straight out of the bit plane: no natural photograph has ASCII in its low bits.',
    technique: 'Weighted-stego estimate, chi-square pairs test, RS analysis, direct payload extraction',
    blindSpot: 'The statistical tests cannot separate low-rate embedding from natural noise; short payloads are found only if they use a common bit layout.',
  },
  dct_analysis: {
    id: 'dct_analysis',
    name: 'Frequency domain',
    short: 'Frequency (DCT)',
    reads: 'The 8x8 block DCT coefficients, where frequency-domain hiding lives.',
    description:
      'Frequency-domain methods hide data in the transform coefficients of each 8x8 block, not in pixels. In a lossless picture, hiding snaps a few coefficients onto a coarse grid, which this detector looks for. In a JPEG it runs trained detectors for F5/nsF5, steghide and OutGuess.',
    technique: 'Grid test on 8x8 block DCT coefficients; trained detectors for JPEG files',
    blindSpot: 'It says data is probably there but cannot read it. It misses hiding that uses fine steps, or a lossless picture that was also saved as JPEG.',
  },
  pdf_structure: {
    id: 'pdf_structure',
    name: 'PDF structure',
    short: 'PDF structure',
    reads: 'The text layer, metadata and active content inside a PDF file.',
    description:
      'A PDF reaches a model two ways: rendered to pixels, and as extracted text. The text layer can hold words that never show on the page: white text, microscopic text, text placed off the page, text in the invisible render mode. A model fed the extracted text reads them and a person does not. This detector lists every text object a reader could not see, scans them and the visible layer for injection, and flags JavaScript, launch actions, attachments and annotation text. The rendered pages also go through the image detectors.',
    technique: 'Text-object inspection with pdfium (colour, size, position, render mode), metadata and action parsing, phrase and classifier matching',
    blindSpot: 'Text baked into a picture inside the PDF is only found by the image detectors, which check the first five pages.',
  },
  cnn_stego: {
    id: 'cnn_stego',
    name: 'Learned classifier',
    short: 'Classifier (CNN)',
    reads: 'Noise patterns in native-resolution crops, through a fixed high-pass filter bank.',
    description:
      'A small convolutional network trained on clean and embedded crops from public photographs. It sees native pixels, never a resized copy, because resizing erases the signal. It only influences a decision if it clears a held-out calibration bar; otherwise it runs and reports a score for information.',
    technique: 'Four-block CNN over a fixed high-pass front end, averaged over native crops',
    blindSpot: 'Trained on the same embedder families it is tested on; unseen schemes are not measured.',
  },
}

// Present only when a steganalysis model has been trained, so it is not in MODULE_ORDER.
MODULE_INFO.deep_stego = {
  id: 'deep_stego',
  name: 'Deep steganalysis',
  short: 'Deep model',
  reads: 'The pixel noise of every 256x256 region.',
  description:
    'A neural network trained on images hidden with classic and content-adaptive methods. It estimates whether data is hidden, the likely method and the amount, and reads the message where that is possible.',
  technique: 'EfficientNet-B0 without early downsampling; soft-decision decoding for neural hiding',
  blindSpot: 'Data hidden with a secret key can be detected at best, never read. Very small payloads are close to undetectable.',
}

// No blend weight, so it is left out of MODULE_ORDER and the weight diagrams.
MODULE_INFO.hidden_content = {
  id: 'hidden_content',
  name: 'Hidden content',
  short: 'Hidden content',
  reads: 'Whatever can be recovered from inside the file.',
  description:
    'Runs the same exact methods as the Find hidden data page: messages and files in pixel bits or JPEG coefficients, pictures inside pictures, cut-off rows, private blocks, encoded or invisible text. What it recovers is judged like any other text, so the gateway never forwards an attack that page could show you.',
  technique: 'Bit-stream, coefficient, structure and neural-decoder recovery',
  blindSpot: 'Data locked with a password or key cannot be read.',
}

export const MODULE_LIST: ModuleInfo[] = [...MODULE_ORDER, 'hidden_content'].map((id) => MODULE_INFO[id])
