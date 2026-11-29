# Geospatial check: OWLv2 zero-shot on aerial images

8 views (1024 x 1024, about 15 cm per pixel) from 4 OpenAerialMap scenes, CC BY 4.0;
providers and records in `SOURCES.md`. No reference labels exist, so this is a visual
check, not a measurement. Labels typed as a new user would: `car, building, tree, road`.

`owlv2_aerial_overlays.jpg` (boxes scoring 0.2 or more; red car, yellow building, green
tree, cyan road), top row: Oruro city 1 and 2, Leyte coast 1 and 2; bottom row: school
(USA) 1 and 2, vineyard 1 and 2. Derived from the CC BY 4.0 images listed in `SOURCES.md`.

| Label | Result |
|---|---|
| car | Works: 21 cars found on the streets of the city centre (best score 0.50). On the school view, small objects on lawns are also taken for cars. |
| building | Works on roofs in the city and at the school, but as large, overlapping boxes. |
| road | Found, but as large boxes over whole areas: roads are long and thin, which boxes describe badly. |
| tree | Fails: not one tree in a palm forest (best score 0.14). Overhead prompts did not help: "a tree seen from above" 0.17, "tree canopy in an aerial photo" 0.18, "a palm tree from above" 0.14. |

Same pattern as in microscopy: objects whose shape stays familiar from above (cars,
buildings) transfer from web photos; objects that look completely different from above
(tree crowns) do not, and need labelled examples and fine-tuning.
