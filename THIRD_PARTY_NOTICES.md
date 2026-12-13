# Third-party notices

## GUI fonts

The Python wheel includes IBM Plex Sans and IBM Plex Mono from Fontsource.
Their SIL Open Font License 1.1 notices ship with the fonts in
`strut_gui/web/dist/fonts/`.

## Modular Mojo runtime

The Linux wheel and command-line tarball redistribute the Modular Inc. Mojo runtime libraries
`libKGENCompilerRTShared.so`, `libAsyncRTRuntimeGlobals.so`, and
`libMSupportGlobals.so` from the `mojo-compiler` distribution under the
[MAX License](licenses/MAX-LICENSE.txt).

## Tcl

The command-line solver ships with the Tcl 9 shared library and script library
from the uv-managed Python build. See the [Tcl license](licenses/TCL-LICENSE.txt).

## SuiteSparse AMD

The Linux wheel and command-line tarball include SuiteSparse 5.10.1's
[AMD library](licenses/SUITESPARSE-AMD-LICENSE.txt) (BSD 3-Clause) and
[SuiteSparse_config library](licenses/SUITESPARSE-CONFIG-LICENSE.txt).

## Purdue University Research Repository wall model

The original Tcl and publication metadata in
`tests/fixtures/opensees/OpenSeesWallExamples/PURR4348/` come from Morgan Broberg
and Amit H. Varma, *OpenSees Models for C-PSW/CF Archetype Structures*, version
1.0 (2023). The archived files are reproduced unchanged under the Creative
Commons Attribution 4.0 International license. The directory also contains
Strut test drivers that load the archived inputs.
[Dataset](https://doi.org/10.4231/9H4P-Z894) ·
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

## STAIRlab OpenSees Gallery

Copyright (c) 2024, Structural Artificial Intelligence Research Lab. The Tcl
examples and helpers in `tests/fixtures/opensees/STAIRlabGallery/` come from
commit `fd3958fde8a3d0a350321b3fbdd3f415ee16e2a2` and use the BSD 3-Clause
license. The vendored upstream Tcl files are unchanged. Strut reconstructs
the HexaExtrusion mesh with a separate Tcl generator in that directory.
[Pinned source](https://github.com/peer-open-source/opensees-gallery/tree/fd3958fde8a3d0a350321b3fbdd3f415ee16e2a2) ·
[BSD 3-Clause license](tests/fixtures/opensees/STAIRlabGallery/LICENSE)

## xara (OpenSeesRT)

Copyright (c) 2024, Claudio M. Perez. Reference setup fetches an unmodified
checkout of xara at `856acc159ca789d4796cf3234ee499a422781c14` under the BSD
2-Clause license. The dialect upgrade uses its Tcl parsers as a reference.
[Pinned source](https://github.com/peer-open-source/xara/tree/856acc159ca789d4796cf3234ee499a422781c14) ·
[BSD 2-Clause license](https://github.com/peer-open-source/xara/blob/856acc159ca789d4796cf3234ee499a422781c14/LICENSE.txt)

## OpenSees Wiki effective-stress slope model

`scripts/slope_recon` reconstructs the October 26, 2010 revision of
`SlopeAnalysis2Deff.tcl` by Chris McGann and Pedro Arduino, University of
Washington. The template and mesh table reproduce the original published Tcl
byte for byte and preserve its attribution. The published Tcl includes no
separate license notice. [OpenSees Wiki source](https://opensees.berkeley.edu/wiki/index.php/File:SlopeAnalysis2Deff.tcl)

## OpenSees specialised models

The Strut FSAM, SFI_MVLEM, ModIMKPeakOriented, HSConstraint, and CatenaryCable
implementations adapt the corresponding OpenSees 3.7.1 C++ implementations to
Mojo. The OpenSees terms are reproduced in [COPYRIGHT.md](COPYRIGHT.md). The
wall and panel models were implemented in OpenSees by Kristijan Kolozvari,
Kutay Orakcal, and John Wallace. Dimitrios G. Lignos wrote ModIMKPeakOriented,
and P. Ibanez and J. A. Abell wrote CatenaryCable.
[OpenSees 3.7.1 source](https://github.com/OpenSees/OpenSees/tree/v3.7.1/SRC)

The elastic shear section, CBDI, and thermal steel and beam implementations
adapt the corresponding OpenSees 3.7.1 C++ formulations to Mojo under the
same terms.

## OpenSeesPy documentation examples

Reference setup downloads the OpenSeesPyDoc archive at
`ce0d8f1ded3c722119c44d5b3a2073c9dce47828` and checks its SHA-256 before
extracting it. The scripts, data, author attributions, and upstream license
remain in that archive. Strut commits the test harness and captured outputs.
The upstream terms allow research, education, and internal use and specify
separate terms for commercial redistribution.
[Pinned source](https://github.com/zhuminjie/OpenSeesPyDoc/tree/ce0d8f1ded3c722119c44d5b3a2073c9dce47828) ·
[Upstream license](https://github.com/zhuminjie/OpenSeesPyDoc/blob/ce0d8f1ded3c722119c44d5b3a2073c9dce47828/LICENSE)

The quad plotting example uses Seweryn Kokot's opsvis 0.94.9 for the original
stress postprocessing and interpolation functions. The dev environment
installs opsvis separately under GPL-3.0.
[opsvis source](https://github.com/sewkokot/opsvis/tree/0.94.9)
