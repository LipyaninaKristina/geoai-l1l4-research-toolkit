# Licensing and third-party rights

## Scope

The licensing scheme separates original research software from original research materials and external content. No single license covers the entire repository.

| Material | Applicable or upstream license | Scope and conditions |
|---|---|---|
| Original project source code and executable notebook code | MIT ([code/LICENSE](code/LICENSE)) | Applies only to code for which the project rights holders can grant permission. Third-party code, notebook data and external dependencies are excluded. |
| Original questionnaire text, author-created diagrams, documentation, and author-generated results/annotations | CC BY 4.0 ([LICENSES/CC-BY-4.0.md](LICENSES/CC-BY-4.0.md)) | Only original contributions over which the project holds rights. External data, quoted text and map layers remain subject to source terms. |
| OpenStreetMap data and derivative databases | ODbL 1.0 | Attribution, share-alike and access obligations as applicable; evaluate the actual processed databases and associated outputs. |
| City of Helsinki geographic data | CC BY 4.0, subject to dataset-specific terms | Credit City of Helsinki, City Survey Services; retain acquisition date and processing details. |
| Helsinki Region Transport GTFS stop data | CC BY 4.0 for HSL data under published terms | Credit HSL and delivery date; OSM-based data retain ODbL. |
| OpenAlex bibliographic metadata | CC0 1.0 (upstream metadata) | Do not assume that third-party abstracts, excerpts or full texts carry the same rights. |
| Third-party software and model weights | Upstream licenses | Not relicensed by this repository. |

## Release authorization

The original project software is licensed under MIT and original research materials under CC BY 4.0, only to the extent that the project rights holders have authority to grant these licenses. Third-party materials and embedded data are excluded. Retain upstream notices. The licenses do not by themselves authorize public redistribution of the mixed-source data or private records.

Before a public release, review the exact mixed-source benchmark (including embedded road graphs in `data/02_benchmark.zip`), all distributed archives and source records, map attribution, third-party text, and any applicable database-share-alike requirements. The external raw-data archive and historical input archive remain outside public Git history until reviewed. The completed named bilingual expert transcriptions and coded assessment records are included with confirmed consent for dissemination. Original signed forms are not distributed. Consent for dissemination is distinct from the licensing of third-party materials.

## Official terms

- MIT: https://opensource.org/license/mit
- CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
- ODbL 1.0: https://opendatacommons.org/licenses/odbl/1-0/
- OpenStreetMap: https://www.openstreetmap.org/copyright
- City of Helsinki: https://www.hel.fi/en/decision-making/information-on-helsinki/maps-and-geospatial-data/make-better-use-of-geospatial-data/open-geographic-data
- HSL: https://www.hsl.fi/en/hsl/open-data
- OpenAlex: https://help.openalex.org/access/pricing/

See [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md) for the dataset-specific provenance.
