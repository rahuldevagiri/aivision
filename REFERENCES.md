# References

## Datasets

Used only to evaluate how well the AI assistance works on different image domains.
The app itself is not built around any of them.

- Ahmad, H. M., & Rahimi, A. (2024). SH17: A dataset for human safety and personal
  protective equipment detection in manufacturing industry. *Journal of Safety Science
  and Resilience*. https://doi.org/10.1016/j.jnlssr.2024.09.002
  License: CC BY-NC-SA 4.0. Images from Pexels.
  Used: 500-image subset of the validation split, 6 of 17 classes
  (person, head, helmet, safety-vest, gloves, glasses).
  Domain: construction sites, factories.

- Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). Microsoft COCO: Common Objects in
  Context. *ECCV 2014*. https://arxiv.org/abs/1405.0312
  License: annotations CC BY 4.0; images from Flickr under the COCO terms of use.
  Used: 300 random images of val2017 (seed 17), all 80 classes, crowd boxes left out
  (`scripts/coco_subset.py`). Domain: street and everyday scenes.

- Shenggan (2017). BCCD: Blood Cell Count and Detection dataset.
  https://github.com/Shenggan/BCCD_Dataset. License: MIT.
  Used: the official test split, 72 images, classes RBC, WBC, Platelets
  (`scripts/bccd_to_coco.py`). Domain: blood smear microscopy.

- OpenAerialMap (https://openaerialmap.org), aerial and drone imagery, CC BY 4.0.
  Used: 8 views from 4 scenes for a visual geospatial check (`results/geospatial_demo/`);
  every scene and its provider are listed in `results/geospatial_demo/SOURCES.md`.
  Domain: aerial images.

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
| Hugging Face Transformers | Loading OWLv2, RT-DETR and SAM, and RT-DETR's matching loss | Apache 2.0 |
| torchvision | Non-maximum suppression (`nms`) | BSD-3-Clause |
| NumPy | IoU, precision, recall and mAP in our own metrics code | BSD-3-Clause |
| Matplotlib | Precision-recall plots in the evaluation | PSF-based (Matplotlib License) |
| tqdm | Progress bars in the evaluation scripts | MPL-2.0 and MIT |
| pycocotools | Test only: checks that our mAP matches the official COCO evaluation | BSD-2-Clause |
| SciPy | Hungarian matching inside RT-DETR's training loss | BSD-3-Clause |
| Tabler Icons (webfont, via jsDelivr) | Icons in the web page | MIT |

## Models

- **OWLv2** (`google/owlv2-base-patch16-ensemble`): Minderer, M., Gritsenko, A., & Houlsby, N. (2023).
  Scaling Open-Vocabulary Object Detection. *NeurIPS 2023*. arXiv:2306.09683. License: Apache 2.0.
  Used zero-shot for text-prompted box proposals. Weights downloaded from Hugging Face and run locally.

- **RT-DETR** (`PekingU/rtdetr_r18vd`): Zhao, Y., Lv, W., Xu, S., et al. (2024).
  DETRs Beat YOLOs on Real-time Object Detection. *CVPR 2024*. arXiv:2304.08069. License: Apache 2.0.
  Pretrained on COCO 2017 (80 classes); fine-tuned with our own training loop (`training/train.py`)
  on reviewed boxes. Weights from Hugging Face, trained on Kaggle, run locally.

- **SAM, Segment Anything** (`facebook/sam-vit-base`): Kirillov, A., Mintun, E., Ravi, N., Mao, H.,
  Rolland, C., Gustafson, L., Xiao, T., Whitehead, S., Berg, A. C., Lo, W.-Y., Dollár, P., & Girshick, R. (2023).
  Segment Anything. *ICCV 2023*. arXiv:2304.02643. License: Apache 2.0.
  Used for smart select: turns a click or box into a mask; our own code turns the mask into a polygon.
  Weights downloaded from Hugging Face and run locally.