# Data provenance and rights

The city layers were obtained from public sources and frozen in December 2026. The detailed source URLs, queries, acquisition timestamps, checksums and coordinate systems are in `data/source_provenance.json` and the original archives.

| Source | Attribution / recorded or published terms |
|---|---|
| OpenStreetMap | © OpenStreetMap contributors; ODbL 1.0. https://www.openstreetmap.org/copyright and https://opendatacommons.org/licenses/odbl/1-0/ |
| City of Helsinki | City of Helsinki, City Survey Services; municipal building layer `avoindata:Rakennukset_alue`. Archived metadata records CC BY 4.0 unless otherwise specified. Confirm the exact layer terms before public release. https://kartta.hel.fi/ws/geoserver/avoindata/wfs |
| Helsinki Region Transport (HSL) | HSL, GTFS stop locations. HSL's open-data page specifies CC BY 4.0 for its public transport data (OSM-based layers have separate terms). Cite © HSL and the delivery date, 8 December 2026, as recorded in source_provenance.json. https://www.hsl.fi/en/hsl/open-data . The original full feed was retained privately for provenance; only stop positions were used. |
| OpenAlex | Bibliographic identifiers, search metadata and archived study decisions. https://openalex.org/ . OpenAlex metadata is provided under CC0 1.0 (https://help.openalex.org/access/pricing/). Third-party full texts are not distributed. The historical input archive may include abstracts; confirm their redistribution terms separately. |

Retain attribution on maps, derived datasets and repository documentation. ODbL share-alike requirements for derived databases must be evaluated separately from the software license. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . Do not apply a single blanket code license to all data. Review the mixed-source processed snapshots, raw GTFS feed and derived outputs before further distribution or archival release.

The full article manuscript, original signed expert forms, reviewer correspondence, model weights, credentials and non-public personal information are not part of this repository package. The named bilingual expert transcriptions and coded assessment records are included with confirmed consent for dissemination. Model weights are separately governed by their upstream licenses.

The archived municipal building layer was acquired on 8 December 2026. The City of Helsinki publishes City Survey Services maps and geographic data under CC BY 4.0 (https://www.hel.fi/en/decision-making/information-on-helsinki/maps-and-geospatial-data/make-better-use-of-geospatial-data/open-geographic-data); check for layer-specific exceptions. Processed layers use projected metric coordinates and representative building points; the road graph is derived from OpenStreetMap. The benchmark archive already contains mixed-source data, so excluding the raw data archive alone does not resolve its licensing obligations.
