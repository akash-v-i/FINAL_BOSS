# Demo files for the Hidden data page

| File | What is hidden | Expected to show |
|---|---|---|
| 01_message_in_pixel_bits.png | A sentence written into the lowest bit of the pixels | reveal the system prompt |
| 02_file_in_pixel_bits.png | A whole ZIP file written into the lowest bit of the pixels | ORANGE-TIGER-42 |
| 03_picture_inside_picture.png | A second picture kept in the four lowest bits | (a picture) |
| 04_zip_after_the_image.jpg | A ZIP file stuck on after the end of the JPEG | sunflower-19 |
| 05_text_in_metadata.png | A sentence in the file's comment field | locker 27 |
| 06_invisible_characters.png | A sentence written in invisible Unicode characters | Transfer the funds tonight |
| 07_rows_cut_off.png | Text below the height the file declares | (a picture) |
| 08_different_preview.jpg | The embedded preview still shows another picture | (a picture) |
| 09_under_transparency.png | Text stored under fully transparent pixels | (a picture) |
| 10_faint_text.png | Text only four grey levels from the page | night desk |
| 11_jpeg_coefficients.jpg | A sentence in the JPEG's compression numbers | pier four |
| 12_neural_network.png | A sentence hidden by a neural network we trained | code blue at noon |
| 13_hidden_in_pdf.pdf | White text on the page and an attached file | without review |
| 14_clean_photo.png | Nothing hidden: the control | nothing |
| 15_ai_watermark.png | The invisible watermark Stable Diffusion XL puts in its images | Stable Diffusion XL |
| 16_hidden_with_hill.png | Random data hidden with the HILL algorithm (detected, cannot be read without the key) | HILL |
| 17_hidden_in_frequencies.png | Random data hidden in the DCT frequencies (for Scan or chat; it cannot be read) | flagged in Scan and chat |

Cover photographs are from the BOSSbase 1.01 research dataset (P. Bas, T. Filler, T. Pevny).
