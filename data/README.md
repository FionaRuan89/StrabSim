# External validation data

The patient data used for external validation are not included in this repository. Obtain them from their providers and place them as follows.

## PEDIG IXT1

- Source: Jaeb Center for Health Research, public datasets of the Pediatric Eye Disease Investigator Group, study IXT1: https://public.jaeb.org/pedig/stdy/153
- Terms: the Jaeb data use terms require acknowledgement of PEDIG and do not permit redistribution.
- Place the unzipped data tables so that this file exists:
  `data/raw/pedig_ixt1/extracted/Data Tables/IXT1Surgery.txt`
  (the scripts read `IXT1Surgery.txt`, `IXT1OcuAlign.txt`, `IXT1MaskedExam.txt` and `IXT1TreatUsed.txt`; the post hoc scripts also read `IXT1Rand.txt`, `IXT1Demographics.txt`, `IXT1CycRef.txt`, `IXT1PtFinalStatus.txt` and `PtRoster.txt` from this folder).

## V-pattern exotropia

- Source: Demer J. Surgical Dosing for V-Pattern Exotropia [Data set]. Zenodo, 2025, version v1. https://doi.org/10.5281/zenodo.15678859 (CC BY 4.0). Original study: Yehezkeli V, et al. Am J Ophthalmol 2025. https://doi.org/10.1016/j.ajo.2025.08.014
- Place the spreadsheet as `data/raw/zenodo_vpattern/vpattern.xlsx`.
- The spreadsheet contains dates; the scripts do not write them to any output.
