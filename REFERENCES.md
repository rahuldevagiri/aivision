# References

## Dataset

- Ahmad, H. M., & Rahimi, A. (2024). SH17: A dataset for human safety and personal
  protective equipment detection in manufacturing industry. *Journal of Safety Science
  and Resilience*. https://doi.org/10.1016/j.jnlssr.2024.09.002
  License: CC BY-NC-SA 4.0. Images from Pexels.
  Used: 500-image subset of the validation split, 6 of 17 classes
  (person, head, helmet, safety-vest, gloves, glasses).

## Libraries

| Library | Used for | License |
|---|---|---|
| FastAPI | Backend web API | MIT |
| Uvicorn | Web server that runs the API | BSD-3-Clause |
| Pydantic | Validating incoming JSON | MIT |
| Pillow | Reading, rotating, resizing and converting images (JPEG, PNG, WebP, BMP, GIF, TIFF) | MIT-CMU |
| pydicom | Reading medical DICOM scans (X-ray, CT, MRI) at upload | MIT |
| SQLite (Python standard library) | Database | Public domain |
| pytest | Automated tests | MIT |
| PyTorch | Running the AI models | BSD-3-Clause |
| Hugging Face Transformers | Loading and running OWLv2 locally | Apache 2.0 |
| torchvision | Non-maximum suppression (`nms`) | BSD-3-Clause |
| NumPy | IoU, precision, recall and mAP in our own metrics code | BSD-3-Clause |
| Matplotlib | Precision-recall plots in the evaluation | PSF-based (Matplotlib License) |
| tqdm | Progress bars in the evaluation scripts | MPL-2.0 and MIT |
| pycocotools | Test only: checks that our mAP matches the official COCO evaluation | BSD-2-Clause |

## Models

- **OWLv2** (`google/owlv2-base-patch16-ensemble`): Minderer, M., Gritsenko, A., & Houlsby, N. (2023).
  Scaling Open-Vocabulary Object Detection. *NeurIPS 2023*. arXiv:2306.09683. License: Apache 2.0.
  Used zero-shot for text-prompted box proposals. Weights downloaded from Hugging Face and run locally.