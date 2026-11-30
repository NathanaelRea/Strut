# OpenSees parity coverage

The inventory follows the Tcl converter dispatch. The tables include enabled and disabled validation manifests and legacy JSON inputs. The audit excludes shell and joint elements and sections used exclusively by shells. Existing multi-element soil cases appear as evidence for the types they use.

Case numbers refer to the index below. Recorder names and options describe the whole case. In a mixed model, an element recorder can target a different element. Reversing displacement identifies both signs of displacement-control increments on the same DOF. Actual yielding and damage require inspecting the response histories. Replay-incomplete entries include source declarations and may omit sourced files or later commands.

The pinned Tcl binary rejects fTruss with “element of type fTruss not known.” Its OpenSees factory in SRC/element/TclElementCommands.cpp depends on OPSDEF_ELEMENT_FEAP. RambergOsgoodSteel and TensionOnly have hand-derived path tests because the pinned Tcl binary rejects both. See [Possible OpenSees bugs](opensees-bugs.md#commands-the-pinned-binary-rejects-or-crashes-on).
The pinned binary reports PSUMAT - NOT DEFINED IN THIS VERSION for PlaneStressUserMaterial. The converter can parse the declaration and the solver rejects it in precheck. The pinned binary also lacks Brick8N, Brick27N, and ElasticCrossAnisotropic. See the [harness notes](harness.md#multi-domain-and-live-tcl).


PlaneStrain is a continuum formulation. The converter has no standalone nDMaterial dispatch for PlaneStrain, InitStrain or InitStress. The InitStrain and InitStress commands are accepted through uniaxialMaterial. Parallel is also a uniaxialMaterial command and has no section dispatch.

## `element`

| Type | Alternate spellings | Cases |
| --- | --- | --- |
| `20_8_BrickUP` |  | 434 |
| `9_4_QuadUP` |  | 116, 117, 156, 447, 467, 469, 481, 482, 500, 504, 515, 529 |
| `ASDAbsorbingBoundary2D` |  | 420, 421 |
| `ASDAbsorbingBoundary3D` |  | 422, 423 |
| `ASDEmbeddedNodeElement` |  | 293, 294, 295, 296, 297, 298, 299 |
| `bbarBrick` |  | — |
| `bbarBrickUP` |  | 427, 428 |
| `bbarQuad` | `mixedQuad` | — |
| `bbarQuadUP` |  | 429, 430 |
| `BeamContact2D` |  | 149, 431, 432 |
| `beamWithHinges` |  | 57, 97, 98, 101, 102, 155, 305 |
| `Brick27N` |  | — |
| `Brick8N` |  | 176 |
| `brickUP` |  | 435, 436 |
| `CatenaryCable` |  | 87, 307 |
| `corotTruss` | `CorotTruss` | 161, 177, 246, 247, 248, 249, 250, 251, 252, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 273, 274, 275, 276, 277, 308 |
| `CoupledZeroLength` |  | 88, 175, 309 |
| `dispBeamColumn` | `dispBeamColumn2d`, `dispBeamColumn3d` | 3, 4, 5, 6, 7, 57, 95, 97, 98, 102, 115, 149, 150, 186, 205, 232, 238, 240, 241, 242, 243, 244, 245, 270, 284, 289, 290, 291, 292, 310, 477, 479, 520, 630 |
| `dispBeamColumnThermal` |  | 75, 76, 77, 78, 79 |
| `elasticBeamColumn` | `elasticBeamColumn2d`, `elasticBeamColumn3d` | 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 43, 44, 47, 53, 54, 56, 57, 58, 63, 64, 65, 66, 71, 74, 93, 94, 95, 96, 97, 98, 99, 102, 110, 112, 118, 119, 120, 121, 122, 123, 124, 125, 126, 131, 134, 152, 153, 154, 155, 157, 158, 159, 161, 162, 169, 171, 172, 179, 180, 181, 186, 194, 196, 197, 198, 200, 203, 204, 205, 224, 229, 269, 270, 279, 280, 281, 284, 292, 311, 312, 431, 432 |
| `elasticForceBeamColumn` |  | 313, 314, 315, 316, 317 |
| `ElasticTimoshenkoBeam` | `elasticTimoshenkoBeam` | 318, 319, 320, 321 |
| `elastomericBearingBoucWen` |  | 322, 323 |
| `elastomericBearingPlasticity` |  | 324, 325 |
| `ElastomericX` |  | 326, 327 |
| `enhancedQuad` |  | 104 |
| `flatSliderBearing` |  | 306, 328, 329 |
| `forceBeamColumn` | `forceBeamColumn2d`, `forceBeamColumn3d`, `nonlinearBeamColumn` | 38, 39, 40, 41, 42, 46, 48, 49, 50, 51, 52, 55, 57, 59, 62, 68, 71, 73, 95, 97, 98, 101, 102, 127, 128, 129, 130, 132, 133, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 157, 158, 159, 160, 161, 171, 172, 179, 180, 181, 182, 183, 192, 193, 195, 197, 199, 200, 205, 331, 332, 478, 480, 533, 534, 613, 614 |
| `forceBeamColumnCBDI` |  | 203, 330 |
| `FourNodeTetrahedron` |  | 333 |
| `fTruss` |  | 187 |
| `HDR` |  | 334, 335 |
| `LeadRubberX` |  | 345, 346 |
| `LysmerTriangle` |  | 470 |
| `mixedBeamColumn` |  | 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373 |
| `MultiFP2d` | `MultiFPB2d` | 374 |
| `MVLEM` |  | 376, 476 |
| `MVLEM_3D` |  | 375 |
| `PileToe3D` | `PileToe3d` | 377, 378 |
| `PML` |  | 510, 512 |
| `PML2D` |  | — |
| `PML2D_12` |  | 507 |
| `PML2D_3` |  | 508 |
| `PML2D_5` |  | 509 |
| `PML2DVISCOUS` | `PMLVISCOUS` | 511 |
| `PML3D` |  | — |
| `PML3DVISCOUS` |  | — |
| `quad` | `stdQuad`, `fourNodeQuad` | 60, 111, 149, 163, 165, 166, 167, 168, 184, 219, 420, 421, 431, 432, 433, 451, 453, 454, 463, 472, 473, 475, 487, 491, 492, 493, 494, 497, 499, 503, 507, 508, 509, 510, 511, 522, 528 |
| `quad3d` |  | 85, 191 |
| `quad8n` |  | 89, 105, 106, 107, 173 |
| `quad9n` |  | — |
| `quadUP` |  | 111, 170, 441, 448, 464, 465, 466, 468, 501, 505, 516, 517, 518, 530 |
| `RJWatsonEqsBearing` |  | 379, 380 |
| `SFI_MVLEM` |  | 229, 230, 450, 524, 525 |
| `SFI_MVLEM_3D` |  | 381, 382, 383 |
| `singleFPBearing` |  | 394, 395 |
| `SSPbrick` |  | — |
| `SSPbrickUP` |  | 164, 228, 449, 474, 485, 488, 523, 526 |
| `SSPquad` |  | 90, 458, 463, 484, 489, 496, 502, 506, 531 |
| `SSPquadUP` | `SSPQuadUP` | 465, 466, 467, 468, 469, 527 |
| `stdBrick` |  | 61, 67, 80, 81, 185, 422, 423, 424, 425, 438, 439, 440, 442, 443, 444, 455, 459, 470, 471, 483, 486, 490, 495, 512, 513, 521 |
| `TenNodeTetrahedron` |  | 396 |
| `tri31` |  | 91, 92, 190 |
| `tri6n` |  | 397 |
| `TripleFrictionPendulum` |  | 398, 399 |
| `truss` | `Truss` | 1, 2, 23, 110, 111, 113, 114, 152, 153, 154, 155, 161, 169, 177, 187, 188, 189, 201, 202, 206, 207, 220, 221, 222, 223, 231, 233, 234, 235, 236, 337, 338, 563, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 588, 589, 590, 596, 597, 598, 599, 600, 601, 602, 603, 606, 630 |
| `twoNodeLink` |  | 24, 25, 26, 27, 28, 29, 162, 400, 565, 566, 572, 573, 579, 586, 606 |
| `zeroLength` |  | 30, 31, 32, 33, 34, 35, 36, 37, 63, 64, 65, 66, 69, 70, 74, 82, 83, 84, 111, 115, 116, 117, 150, 155, 161, 164, 165, 166, 167, 168, 189, 208, 209, 225, 226, 227, 229, 239, 253, 254, 255, 268, 269, 271, 272, 278, 282, 283, 285, 286, 287, 288, 322, 323, 324, 325, 326, 327, 328, 329, 334, 335, 345, 346, 379, 380, 394, 395, 398, 399, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 431, 432, 462, 463, 464, 465, 466, 467, 468, 469, 514, 519, 532, 535, 536, 537, 538, 539, 540, 541, 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, 561, 562, 564, 576, 587, 591, 592, 593, 594, 595, 604, 605, 607, 608, 609, 610, 611, 612, 615, 616, 617, 618, 619, 620, 621, 622, 623, 624 |
| `zeroLengthContact2D` |  | 401 |
| `zeroLengthContact3D` |  | 402, 403 |
| `zeroLengthContactASDimplex` |  | 404, 405, 406, 407, 408 |
| `zeroLengthContactNTS2D` |  | 409, 410 |
| `zeroLengthInterface2D` |  | 411, 412 |
| `zeroLengthND` |  | 413, 414, 415, 416, 417, 418 |
| `zeroLengthSection` |  | 151, 178, 419, 446, 452 |

## `uniaxialMaterial`

| Type | Alternate spellings | Cases |
| --- | --- | --- |
| `BarSlip` |  | 563 |
| `Bilin` |  | 155, 607 |
| `Bilin02` |  | 564 |
| `BilinearOilDamper` |  | 565, 566 |
| `BoucWen` |  | 567 |
| `Concrete01` |  | 1, 68, 71, 151, 157, 158, 159, 160, 171, 172, 178, 179, 180, 181, 182, 183, 186, 192, 193, 195, 197, 199, 200, 520 |
| `Concrete02` |  | 2, 62, 129, 130, 132, 135, 138, 142, 145, 147, 238, 240, 241, 242, 243, 244, 245, 270, 284, 289, 290, 291, 292, 419, 608, 621 |
| `Concrete04` |  | 568 |
| `Concrete06` |  | 569 |
| `Concrete07` |  | 570 |
| `ConcreteCM` |  | 229, 230, 375, 376, 381, 382, 383, 450, 476, 524, 525, 609 |
| `ConfinedConcrete01` |  | 571 |
| `CoulombDamper` |  | 572 |
| `Damper` | `DamperMaterial` | 573 |
| `Elastic` |  | 3, 4, 5, 7, 8, 10, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 40, 41, 57, 63, 64, 65, 66, 68, 69, 70, 71, 82, 83, 84, 95, 97, 98, 101, 102, 111, 113, 114, 115, 127, 128, 133, 136, 140, 144, 145, 146, 147, 148, 150, 152, 153, 154, 155, 161, 177, 187, 188, 189, 200, 201, 205, 208, 209, 220, 221, 222, 223, 225, 226, 227, 232, 246, 247, 248, 249, 250, 251, 252, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 273, 274, 275, 276, 277, 278, 300, 301, 302, 303, 304, 305, 306, 310, 322, 323, 324, 325, 326, 327, 328, 329, 334, 335, 337, 338, 345, 346, 379, 380, 394, 395, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 419, 431, 432, 450, 476, 524, 539, 540, 541, 544, 545, 548, 552, 557, 558, 560, 561, 562, 564, 565, 566, 568, 569, 570, 571, 572, 573, 574, 576, 578, 579, 586, 587, 595, 599, 601, 604, 605, 606, 607, 608, 609, 611, 612, 613, 614, 616, 619, 620, 622, 630 |
| `ElasticBilin` | `ElasticBilinear` | 88, 175, 309, 575, 610 |
| `ElasticMultiLinear` |  | 577 |
| `ElasticPP` |  | 63, 64, 65, 66, 70, 74, 83, 188, 189, 209, 220, 221, 222, 223, 300, 301, 303, 304, 400, 413, 414, 415, 416, 417, 611, 621 |
| `ElasticPPGap` |  | 578 |
| `ENT` |  | 111, 374, 612 |
| `Fatigue` |  | 73, 161, 613, 614 |
| `Hardening` |  | 139, 143, 146, 148, 615 |
| `Hertzdamp` | `HertzDamp` | 579 |
| `Hysteretic` |  | 305, 375, 376, 616 |
| `HystereticAsym` |  | 206, 617 |
| `HystereticSM` |  | 580, 581 |
| `HystereticSmooth` |  | 207, 618 |
| `IMKBilin` |  | 582 |
| `IMKPinching` |  | 583 |
| `InitStrain` | `InitStrainMaterial` | 584 |
| `InitStress` | `InitStressMaterial` | 585 |
| `Maxwell` | `MaxwellMaterial` | 586 |
| `MinMax` |  | 62, 619 |
| `ModIMKPeakOriented` |  | 229, 269, 620 |
| `ModIMKPinching` |  | 587 |
| `MultiLinear` |  | 588 |
| `Parallel` |  | 63, 64, 65, 66, 111, 568, 569, 570, 571, 578, 601, 621 |
| `Pinching4` |  | 589, 590 |
| `PyLiq1` |  | 462, 463, 464, 465, 466, 467, 468, 469 |
| `PySimple1` |  | 115, 150, 514 |
| `PySimple2` |  | 591, 592 |
| `PySimple3` |  | 593, 594 |
| `QbSandCPT` |  | 595 |
| `QzSimple1` |  | 150, 519 |
| `RambergOsgoodSteel` |  | — |
| `Ratchet` |  | 225, 622 |
| `ReinforcingSteel` |  | 596, 597 |
| `SelfCentering` |  | 598 |
| `Series` |  | 599 |
| `Steel01` |  | 38, 39, 45, 62, 71, 127, 128, 133, 136, 140, 144, 151, 157, 158, 159, 160, 171, 172, 174, 178, 179, 180, 181, 182, 183, 186, 192, 193, 195, 197, 199, 200, 202, 231, 233, 234, 235, 239, 271, 272, 316, 317, 331, 332, 336, 337, 338, 339, 340, 341, 342, 343, 344, 349, 350, 351, 352, 353, 354, 355, 356, 359, 360, 361, 362, 363, 364, 365, 366, 369, 370, 371, 372, 373, 374, 379, 380, 520, 535, 536, 537, 538, 542, 543, 546, 547, 549, 550, 551, 553, 554, 555, 556, 559, 573 |
| `Steel01Thermal` |  | 75, 76, 77, 78, 79 |
| `Steel02` |  | 62, 68, 73, 110, 129, 130, 132, 135, 138, 142, 145, 147, 161, 169, 229, 236, 237, 238, 240, 241, 242, 243, 244, 245, 253, 254, 255, 268, 270, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 302, 305, 308, 316, 317, 349, 350, 351, 352, 353, 354, 355, 356, 359, 360, 361, 362, 363, 364, 365, 366, 369, 370, 371, 372, 373, 387, 388, 389, 390, 391, 392, 393, 400, 419, 437, 461, 533, 584, 585, 599, 613, 614, 619, 621, 623 |
| `Steel02Fatigue` |  | 600 |
| `Steel4` |  | 601 |
| `SteelBRB` |  | 602 |
| `SteelMP` |  | 603 |
| `SteelMPF` |  | 230, 375, 376, 381, 382, 383, 476, 525, 624 |
| `TensionOnly` |  | — |
| `TzLiq1` |  | 463, 464, 465, 466, 467, 468, 469 |
| `TzSandCPT` |  | 604 |
| `TzSimple1` |  | 150, 532 |
| `ViscoelasticGap` |  | 605 |
| `Viscous` |  | 116, 117, 164, 165, 166, 167, 168 |
| `ViscousDamper` |  | 162, 606 |

## `nDMaterial`

| Type | Alternate spellings | Cases |
| --- | --- | --- |
| `ASDConcrete3D` |  | 424, 425, 426 |
| `BeamFiber` | `BeamFiberMaterial` | 479, 480 |
| `BeamFiber2d` | `BeamFiberMaterial2d` | 477, 478, 534 |
| `BoundingCamClay` |  | 433 |
| `ConcreteS` |  | 110, 169, 237, 437, 461 |
| `ContactMaterial2D` |  | 149, 431, 432 |
| `CycLiqCP` |  | 438, 439 |
| `CycLiqCPSP` |  | 440, 441 |
| `DruckerPrager` |  | 61, 80, 81, 333, 396, 422, 423, 427, 428, 435, 436, 442, 443, 470, 512 |
| `ElasticCrossAnisotropic` |  | 176 |
| `ElasticIsotropic` | `ElasticIsotropic3D` | 60, 67, 72, 85, 86, 89, 90, 91, 92, 104, 105, 106, 107, 108, 109, 163, 170, 173, 184, 185, 190, 191, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 228, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 413, 414, 415, 416, 418, 429, 431, 432, 512, 515, 516, 526, 625, 626, 627, 628, 629 |
| `ElasticOrthotropic` | `ElasticOrthotropic3D` | 444, 445 |
| `FluidSolidPorous` |  | 447, 448, 449, 463 |
| `FSAM` |  | 229, 230, 381, 382, 383, 450, 524, 525 |
| `InitialStateAnalysisWrapper` |  | 149, 451, 466, 467, 468, 469 |
| `J2CyclicBoundingSurface` |  | 453, 454 |
| `J2Plasticity` | `J2` | 455, 456, 457, 458, 459, 460, 477, 478, 479, 480, 534 |
| `ManzariDafalias` |  | 471, 472, 473, 474 |
| `MultiYieldSurfaceClay` |  | 475 |
| `PlaneStress` |  | 426, 445, 457, 498 |
| `PlaneStressUserMaterial` |  | — |
| `PlasticDamageConcrete3d` | `PlasticDamageConcrete` | 45, 174, 495, 498 |
| `PlasticDamageConcretePlaneStress` |  | 496, 497, 498 |
| `PlateFiber` |  | 45, 72, 108, 109, 174, 210, 211, 212, 213, 214, 215, 216, 217, 218, 384, 385, 386, 426, 445, 456, 457, 460, 498, 625, 626, 627, 628, 629 |
| `PlateFromPlaneStress` | `PlateFromPlaneStressMaterial` | 45, 110, 169, 174, 237, 387, 388, 389, 390, 391, 392, 393, 426, 437, 445, 457, 461, 498 |
| `PlateRebar` | `PlateRebarMaterial` | 45, 110, 169, 174, 237, 387, 388, 389, 390, 391, 392, 393, 437, 461 |
| `PM4Sand` |  | 499, 500, 501, 502 |
| `PM4Silt` |  | 503, 504, 505, 506 |
| `PressureDependentElastic3D` |  | 513 |
| `PressureDependMultiYield` |  | 165, 166, 468, 493 |
| `PressureDependMultiYield02` |  | 111, 116, 117, 149, 164, 451, 463, 464, 465, 466, 467, 469, 481, 482, 483, 484, 485, 486, 487, 488, 489, 517, 518 |
| `PressureDependMultiYield03` |  | 490, 491, 492 |
| `PressureIndependMultiYield` |  | 111, 117, 156, 167, 168, 397, 417, 420, 421, 430, 434, 447, 448, 449, 494, 507, 508, 509, 510, 511, 527 |
| `SAniSandMS` |  | 521, 522, 523 |
| `stressDensity` | `StressDensity` | 528, 529, 530, 531 |

## `section`

| Type | Alternate spellings | Cases |
| --- | --- | --- |
| `Aggregator` | `AggregatorSection2d`, `AggregatorSection3d` | 57, 62, 71, 97, 98, 101, 102, 115, 127, 128, 133, 136, 140, 144, 145, 146, 147, 148, 150, 155, 161, 200, 305, 419 |
| `Elastic` | `ElasticSection2d`, `ElasticSection3d` | 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 42, 46, 48, 49, 50, 51, 52, 55, 57, 58, 59, 93, 94, 95, 97, 98, 100, 101, 102, 103, 110, 115, 135, 136, 137, 141, 149, 150, 169, 177, 183, 203, 205, 313, 314, 315, 316, 317, 320, 321, 330, 347, 348, 357, 358, 367, 368, 369, 370 |
| `Elliptical2` | `Elliptical` | 446 |
| `Fiber` | `fiberSec`, `FiberSection2d`, `FiberSection3d` | 3, 4, 5, 7, 38, 39, 40, 41, 57, 62, 68, 71, 73, 95, 97, 98, 102, 129, 130, 132, 135, 138, 139, 142, 145, 146, 147, 148, 151, 157, 158, 159, 160, 161, 171, 172, 178, 179, 180, 181, 182, 183, 186, 192, 193, 195, 197, 199, 205, 223, 232, 238, 240, 241, 242, 243, 244, 245, 270, 284, 289, 290, 291, 292, 310, 316, 317, 331, 332, 349, 350, 351, 352, 353, 354, 355, 356, 359, 360, 361, 362, 363, 364, 365, 366, 369, 370, 371, 372, 373, 419, 613, 614, 630 |
| `FiberThermal` |  | 75, 76 |
| `Iso2spring` |  | 452 |
| `NDFiber` |  | 477, 478, 479, 480 |
| `PlateFiber` |  | 45, 72, 108, 109, 174, 210, 211, 212, 213, 214, 215, 216, 217, 218, 384, 385, 386, 426, 456, 460, 498, 625, 626, 627, 628, 629 |
| `RCSection2d` |  | 520 |
| `Uniaxial` | `Generic1D`, `Generic1d`, `uniaxial_axial` | 97, 101, 223 |
| `WFSection2d` | `WSection2d` | 533, 534 |

## `patch`

| Type | Alternate spellings | Cases |
| --- | --- | --- |
| `circ` |  | 62, 71 |
| `quadr` | `quad` | 7, 39, 73, 75, 76, 95, 129, 130, 132, 135, 138, 139, 142, 145, 146, 147, 148, 161, 182, 183, 192, 193, 195, 205 |
| `rect` |  | 3, 4, 5, 38, 40, 41, 57, 68, 97, 98, 102, 151, 157, 158, 159, 160, 171, 172, 178, 179, 180, 181, 186, 197, 199, 223, 232, 238, 240, 241, 242, 243, 244, 245, 270, 284, 289, 290, 291, 292, 310, 419, 477, 478, 479, 480, 613, 614, 630 |

## `layer`

| Type | Alternate spellings | Cases |
| --- | --- | --- |
| `circ` |  | 62, 71 |
| `straight` |  | 68, 110, 129, 130, 132, 135, 138, 142, 145, 147, 151, 157, 158, 159, 160, 169, 171, 172, 178, 179, 180, 181, 182, 183, 186, 192, 193, 195, 197, 199, 238, 240, 241, 242, 243, 244, 245, 270, 284, 289, 290, 291, 292, 419, 613, 614 |

## Case index

| # | Case | Model and analysis | Recorder types | Options and loading |
| --- | --- | --- | --- | --- |
| 1 | [concrete01_truss_compression](../tests/validation/concrete01_truss_compression/concrete01_truss_compression.json) | 2D, static_nonlinear | node_displacement | — |
| 2 | [concrete02_truss_tension_compression](../tests/validation/concrete02_truss_tension_compression/concrete02_truss_tension_compression.json) | 2D, static_nonlinear | node_displacement | — |
| 3 | [disp_beam_column2d_fiber_cantilever](../tests/validation/disp_beam_column2d_fiber_cantilever/disp_beam_column2d_fiber_cantilever.json) | 2D, static_linear | node_displacement | — |
| 4 | [disp_beam_column3d_fiber_cantilever](../tests/validation/disp_beam_column3d_fiber_cantilever/disp_beam_column3d_fiber_cantilever.json) | 3D, static_linear | element_force, node_displacement, section_deformation, section_force | — |
| 5 | [disp_beam_column3d_fiber_cantilever_pdelta](../tests/validation/disp_beam_column3d_fiber_cantilever_pdelta/disp_beam_column3d_fiber_cantilever_pdelta.json) | 3D, static_nonlinear | element_force, node_displacement | — |
| 6 | [disp_beam_column3d_portal_benchmark](../tests/validation/disp_beam_column3d_portal_benchmark/disp_beam_column3d_portal_benchmark.json) | 3D, static_linear | element_force, node_displacement | — |
| 7 | [disp_beam_column3d_quad_patch_cantilever](../tests/validation/disp_beam_column3d_quad_patch_cantilever/disp_beam_column3d_quad_patch_cantilever.json) | 3D, static_nonlinear | element_force, node_displacement | — |
| 8 | [elastic_beam_cantilever](../tests/validation/elastic_beam_cantilever/elastic_beam_cantilever.json) | 2D, static_linear | node_displacement | — |
| 9 | [elastic_beam_column_3d_basic](../tests/validation/elastic_beam_column_3d_basic/elastic_beam_column_3d_basic.json) | 3D, static_linear | node_displacement | — |
| 10 | [elastic_corotational_cantilever](../tests/validation/elastic_corotational_cantilever/elastic_corotational_cantilever.json) | 2D, static_nonlinear | element_force, envelope_element_force, node_displacement | — |
| 11 | [elastic_frame_3d_portal](../tests/validation/elastic_frame_3d_portal/elastic_frame_3d_portal.json) | 3D, static_linear | node_displacement | — |
| 12 | [elastic_frame_3d_portal_sparse_sym](../tests/validation/elastic_frame_3d_portal_sparse_sym/elastic_frame_3d_portal_sparse_sym.json) | 3D, static_linear | node_displacement | — |
| 13 | [elastic_frame_3d_portal_superlu](../tests/validation/elastic_frame_3d_portal_superlu/elastic_frame_3d_portal_superlu.json) | 3D, static_linear | node_displacement | — |
| 14 | [elastic_frame_portal](../tests/validation/elastic_frame_portal/elastic_frame_portal.json) | 2D, static_linear | node_displacement | — |
| 15 | [elastic_frame_two_bay](../tests/validation/elastic_frame_two_bay/elastic_frame_two_bay.json) | 2D, static_linear | node_displacement | — |
| 16 | [elastic_frame_two_story](../tests/validation/elastic_frame_two_story/elastic_frame_two_story.json) | 2D, static_linear | node_displacement | — |
| 17 | [elastic_pdelta_cantilever](../tests/validation/elastic_pdelta_cantilever/elastic_pdelta_cantilever.json) | 2D, static_nonlinear | element_force, node_displacement | — |
| 18 | [elastic_time_series_constant](../tests/validation/elastic_time_series_constant/elastic_time_series_constant.json) | 2D, static_linear | node_displacement | — |
| 19 | [elastic_time_series_linear](../tests/validation/elastic_time_series_linear/elastic_time_series_linear.json) | 2D, static_linear | node_displacement | — |
| 20 | [elastic_time_series_path](../tests/validation/elastic_time_series_path/elastic_time_series_path.json) | 2D, static_linear | node_displacement | — |
| 21 | [elastic_time_series_trig](../tests/validation/elastic_time_series_trig/elastic_time_series_trig.json) | 2D, static_linear | node_displacement | — |
| 22 | [elastic_transient_newmark_path](../tests/validation/elastic_transient_newmark_path/elastic_transient_newmark_path.json) | 2D, transient_linear | node_displacement | — |
| 23 | [elastic_truss_3d_basic](../tests/validation/elastic_truss_3d_basic/elastic_truss_3d_basic.json) | 3D, static_linear | node_displacement | — |
| 24 | [elastic_two_node_link_2d_pdelta](../tests/validation/elastic_two_node_link_2d_pdelta/elastic_two_node_link_2d_pdelta.json) | 2D, static_linear | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | — |
| 25 | [elastic_two_node_link_2d_shear_dist](../tests/validation/elastic_two_node_link_2d_shear_dist/elastic_two_node_link_2d_shear_dist.json) | 2D, static_linear | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | — |
| 26 | [elastic_two_node_link_3d_oriented_transient_mass](../tests/validation/elastic_two_node_link_3d_oriented_transient_mass/elastic_two_node_link_3d_oriented_transient_mass.json) | 3D, transient_linear | element_force, node_displacement | — |
| 27 | [elastic_two_node_link_3d_pdelta](../tests/validation/elastic_two_node_link_3d_pdelta/elastic_two_node_link_3d_pdelta.json) | 3D, static_linear | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | — |
| 28 | [elastic_two_node_link_3d_shear_rot](../tests/validation/elastic_two_node_link_3d_shear_rot/elastic_two_node_link_3d_shear_rot.json) | 3D, static_linear | element_force, node_displacement | — |
| 29 | [elastic_two_node_link_basic](../tests/validation/elastic_two_node_link_basic/elastic_two_node_link_basic.json) | 2D, static_linear | node_displacement | — |
| 30 | [elastic_zero_length_2d_rotational](../tests/validation/elastic_zero_length_2d_rotational/elastic_zero_length_2d_rotational.json) | 2D, static_linear | element_force, node_displacement | — |
| 31 | [elastic_zero_length_3d_oriented](../tests/validation/elastic_zero_length_3d_oriented/elastic_zero_length_3d_oriented.json) | 3D, static_linear | element_force, node_displacement | — |
| 32 | [elastic_zero_length_3d_rot_local](../tests/validation/elastic_zero_length_3d_rot_local/elastic_zero_length_3d_rot_local.json) | 3D, static_linear | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | — |
| 33 | [elastic_zero_length_basic](../tests/validation/elastic_zero_length_basic/elastic_zero_length_basic.json) | 2D, static_linear | node_displacement | — |
| 34 | [elastic_zero_length_damp_mats_transient](../tests/validation/elastic_zero_length_damp_mats_transient/elastic_zero_length_damp_mats_transient.json) | 2D, transient_linear | element_force, node_displacement | — |
| 35 | [elastic_zero_length_damp_transient](../tests/validation/elastic_zero_length_damp_transient/elastic_zero_length_damp_transient.json) | 2D, transient_linear | element_force, node_displacement | — |
| 36 | [elastic_zero_length_multi_dir](../tests/validation/elastic_zero_length_multi_dir/elastic_zero_length_multi_dir.json) | 3D, static_linear | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | — |
| 37 | [elastic_zero_length_rayleigh_transient](../tests/validation/elastic_zero_length_rayleigh_transient/elastic_zero_length_rayleigh_transient.json) | 2D, transient_linear | element_force, node_displacement | — |
| 38 | [force_beam_column2d_fiber_cantilever](../tests/validation/force_beam_column2d_fiber_cantilever/force_beam_column2d_fiber_cantilever.json) | 2D, static_nonlinear | element_force, node_displacement | — |
| 39 | [force_beam_column2d_quad_patch_cantilever](../tests/validation/force_beam_column2d_quad_patch_cantilever/force_beam_column2d_quad_patch_cantilever.json) | 2D, static_nonlinear | element_force, node_displacement | — |
| 40 | [force_beam_column3d_fiber_cantilever](../tests/validation/force_beam_column3d_fiber_cantilever/force_beam_column3d_fiber_cantilever.json) | 3D, static_linear | element_force, node_displacement, section_deformation, section_force | — |
| 41 | [force_beam_column3d_fiber_cantilever_pdelta](../tests/validation/force_beam_column3d_fiber_cantilever_pdelta/force_beam_column3d_fiber_cantilever_pdelta.json) | 3D, static_nonlinear | element_force, node_displacement | — |
| 42 | [force_beam_column3d_portal_benchmark](../tests/validation/force_beam_column3d_portal_benchmark/force_beam_column3d_portal_benchmark.json) | 3D, static_linear | element_force, node_displacement | — |
| 43 | [gallery_concrete2x2x2d_rcframe3](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/Concrete2x2x2D/RCFrame3.tcl) | 2D, Static, Step | — | Linear, LoadControl, Plain |
| 44 | [gallery_concrete2x2x2d_rcframe5](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/Concrete2x2x2D/RCFrame5.tcl) | 2D, Transient | node_displacement | Linear, Newmark, UniformExcitation |
| 45 | [gallery_concretepanel_concretepanel](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/ConcretePanel/ConcretePanel.tcl) | 3D, Disabled, Replay incomplete | — | — |
| 46 | [gallery_corotational02_01_test01_force_geom01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/01/Test01-Force-Geom01.tcl) | 3D, Static, Replay incomplete, Step | — | Corotational, LoadControl, Plain |
| 47 | [gallery_corotational02_01_test01_prism_geom01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/01/Test01-Prism-Geom01.tcl) | 3D, Static, Replay incomplete, Step | — | Corotational, LoadControl, Plain |
| 48 | [gallery_corotational02_02_test02_force_geom01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/02/Test02-Force-Geom01.tcl) | 3D, Static, Replay incomplete | — | Corotational, LoadControl, Plain |
| 49 | [gallery_corotational02_03_test03_force_geom01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/03/Test03-Force-Geom01.tcl) | 3D, Static, Replay incomplete | — | Corotational, LoadControl, Plain |
| 50 | [gallery_corotational02_05_test05_force_geom01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/05/Test05-Force-Geom01.tcl) | 3D, Static | — | Corotational, LoadControl, Plain |
| 51 | [gallery_corotational02_05_test05_force_linear](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/05/Test05-Force-Linear.tcl) | 3D, Static | — | Linear, LoadControl, Plain |
| 52 | [gallery_corotational02_05_test05_force_linear02](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/05/Test05-Force-Linear02.tcl) | 3D, Static | — | Linear, LoadControl, Plain |
| 53 | [gallery_corotational02_05_test05_prism_geom01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/05/Test05-Prism-Geom01.tcl) | 3D, Static | — | Corotational, LoadControl, Plain |
| 54 | [gallery_corotational02_05_test05_prism_linear](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/05/Test05-Prism-Linear.tcl) | 3D, Static, Step | — | Linear, LoadControl, Plain |
| 55 | [gallery_corotational02_06_test06_force_geom01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/06/Test06-Force-Geom01.tcl) | 3D, Static | — | Corotational, LoadControl, Plain |
| 56 | [gallery_corotational02_06_test06_prism_geom01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/corotational02/06/Test06-Prism-Geom01.tcl) | 3D, Static | — | Corotational, LoadControl, Plain |
| 57 | [gallery_en_benchmarks_frame_0002_test_beamsandsections3d](../tests/fixtures/opensees/STAIRlabGallery/content/en/benchmarks/frame-0002/test_BeamsAndSections3D.tcl) | 3D, Static, Replay incomplete | — | Linear, LoadControl, Plain, -section, -shear, -transform, -A, -G, -Iy, -Iz, -J, -torsion |
| 58 | [gallery_en_benchmarks_frame_0004_test_3d](../tests/fixtures/opensees/STAIRlabGallery/content/en/benchmarks/frame-0004/_test-3d.tcl) | 3D, Static, Replay incomplete | — | PDelta, LoadControl, Plain, -section, -transform |
| 59 | [gallery_en_benchmarks_frame_0005_case_2](../tests/fixtures/opensees/STAIRlabGallery/content/en/benchmarks/frame-0005/Case_2.tcl) | 2D, Static, Replay incomplete | — | Corotational, LoadControl, Plain |
| 60 | [gallery_en_benchmarks_model_0010_test](../tests/fixtures/opensees/STAIRlabGallery/content/en/benchmarks/model-0010/test.tcl) | 2D, Static, Replay incomplete | — | LoadControl, Plain |
| 61 | [gallery_en_benchmarks_solid_0102_test](../tests/fixtures/opensees/STAIRlabGallery/content/en/benchmarks/solid-0102/test.tcl) | 3D, Disabled, Replay incomplete | — | -Fo, -Fs, -Fy, -G, -H, -Hsat, -K, -Rbar, -Rvol, -delta2, -density, -theta |
| 62 | [gallery_framecycling_column_cycles](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/FrameCycling/column_cycles.tcl) | 2D, Static, Disabled | node_displacement, node_reaction | Corotational, LoadControl, Plain, -max, -min, -GJ, -section, patch circ angular limits, layer circ angular limits |
| 63 | [gallery_framehinges_zerolength01](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/FrameHinges/ZeroLength01.tcl) | 2D, Static | Node 2 | Linear, LoadControl, Plain, -dir, -mat |
| 64 | [gallery_framehinges_zerolength02](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/FrameHinges/ZeroLength02.tcl) | 2D, Static | Node 2 | Linear, LoadControl, Plain, -dir, -mat, -orient |
| 65 | [gallery_framehinges_zerolength03](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/FrameHinges/ZeroLength03.tcl) | 2D, Static | Node 3 | Linear, LoadControl, Plain, -dir, -mat |
| 66 | [gallery_framehinges_zerolength05](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/FrameHinges/ZeroLength05.tcl) | 2D, Static | — | Linear, LoadControl, Plain, -dir, -mat |
| 67 | [gallery_hexaextrusion_hexa](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/HexaExtrusion/hexa_generated.tcl) | 3D, Static | — | LoadControl, Plain |
| 68 | [gallery_modelingdiaphragms2d_modelingdiaphragms2d](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/ModelingDiaphragms2D/ModelingDiaphragms2D.tcl) | 2D, Static, Disabled, Replay incomplete | EnvelopeElement basicDeformation, EnvelopeElement force | Linear, LoadControl, Plain |
| 69 | [gallery_newmarkfamily_test_mdof](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/NewmarkFamily/test_mdof.tcl) | 1D, Transient, Replay incomplete | Node disp | Newmark, Plain, -dir, -doRayleigh, -mat |
| 70 | [gallery_newmarkfamily_test_newmark](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/NewmarkFamily/test_newmark.tcl) | 1D, Transient, Replay incomplete | — | Newmark, Plain, -dir, -mat |
| 71 | [gallery_portalframe_portalframe](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/PortalFrame/PortalFrame.tcl) | 3D, Replay incomplete | Element force, Node 1 | Linear, -GJ, -section, patch circ angular limits, layer circ angular limits |
| 72 | [gallery_shelltwist_twist_beam](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/ShellTwist/twist-beam.tcl) | 3D, Static, Disabled | node_displacement | LoadControl, Plain |
| 73 | [gallery_steelbracedportal_cb_portalframe](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/SteelBracedPortal/CB_PortalFrame.tcl) | 3D, Disabled, Replay incomplete | — | -section, -transform, -E0, -m, -A, -E, -G, -GJ, -Iy, -Iz, -J |
| 74 | [gallery_steelframe2d_steelframe1](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/SteelFrame2D/SteelFrame1.tcl) | 2D, Replay incomplete | Node 1 | Linear, Plain, -dir, -mat |
| 75 | [gallery_thermalexamples_thermalexample1_files_example1](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/thermalExamples/thermalexample1/files/Example1.tcl) | 2D, Static | node_displacement | Linear, LoadControl, Plain, -GJ |
| 76 | [gallery_thermalexamples_thermalexample2_files_example2](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/thermalExamples/thermalexample2/files/Example2.tcl) | 2D, Static | node_displacement, node_reaction, section_force | Linear, LoadControl, Plain, -GJ |
| 77 | [gallery_thermalexamples_thermalexample3_files_example3](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/thermalExamples/thermalexample3/files/Example3.tcl) | 2D, Disabled, Replay incomplete | — | -GJ |
| 78 | [gallery_thermalexamples_thermalexample4_files_example4](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/thermalExamples/thermalexample4/files/Example4.tcl) | 2D, Disabled, Replay incomplete | — | -GJ |
| 79 | [gallery_thermalexamples_thermalexample5_files_example5](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/thermalExamples/thermalexample5/files/Example5.tcl) | 2D, Disabled, Replay incomplete | — | -GJ |
| 80 | [gallery_triaxial_drucker_drucker](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/triaxial-drucker/drucker.tcl) | 3D, Disabled, Replay incomplete | — | -Fo, -Fs, -Fy, -G, -H, -Hsat, -K, -Rbar, -Rvol, -delta2, -density, -theta |
| 81 | [gallery_triaxial_drucker_drucker_old](../tests/fixtures/opensees/STAIRlabGallery/content/en/examples/triaxial-drucker/drucker-old.tcl) | 3D, Replay incomplete | Element state, Element strain, Element stress, Node disp | — |
| 82 | [gallery_validation_basic_test_mdof](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Basic/test_mdof.tcl) | 1D, Transient, Replay incomplete | Node disp | Newmark, Plain, -dir, -doRayleigh, -mat |
| 83 | [gallery_validation_basic_test_newmark](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Basic/test_newmark.tcl) | 1D, Transient, Replay incomplete | — | Newmark, Plain, -dir, -mat |
| 84 | [gallery_validation_basic_test_sdof](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Basic/test_sdof.tcl) | 1D, Transient, Replay incomplete | — | Newmark, Plain, -dir, -mat |
| 85 | [gallery_validation_elements_quad3d](../tests/fixtures/opensees/STAIRlabGallery/content/validation/elements/Quad3d.tcl) | 3D, Static, Transient | — | LoadControl, Newmark, Plain |
| 86 | [gallery_validation_elements_testelement_asdshelq4](../tests/fixtures/opensees/STAIRlabGallery/content/validation/elements/TestElement_ASDShelQ4.tcl) | 3D, Disabled, Replay incomplete | Element force | -corotational |
| 87 | [gallery_validation_elements_testelement_catenary](../tests/fixtures/opensees/STAIRlabGallery/content/validation/elements/TestElement_Catenary.tcl) | 3D, Static | element_force, node_displacement | LoadControl, Plain |
| 88 | [gallery_validation_elements_testelement_coupledzerolength](../tests/fixtures/opensees/STAIRlabGallery/content/validation/elements/TestElement_CoupledZeroLength.tcl) | 3D, Static | node_displacement | LoadControl, Plain |
| 89 | [gallery_validation_elements_testelement_quad9_bending](../tests/fixtures/opensees/STAIRlabGallery/content/validation/elements/TestElement_Quad9_Bending.tcl) | 2D, Static, Replay incomplete | — | Plain |
| 90 | [gallery_validation_elements_testelement_sspquad](../tests/fixtures/opensees/STAIRlabGallery/content/validation/elements/TestElement_SSPquad.tcl) | 2D, Replay incomplete | — | — |
| 91 | [gallery_validation_elements_testelement_tri31_patch](../tests/fixtures/opensees/STAIRlabGallery/content/validation/elements/TestElement_Tri31_Patch.tcl) | 2D, Static, Step | node_displacement | LoadControl, Plain |
| 92 | [gallery_validation_elements_tri31_patch](../tests/fixtures/opensees/STAIRlabGallery/content/validation/elements/Tri31.Patch.tcl) | 2D, Static, Step | node_displacement | LoadControl, Plain |
| 93 | [gallery_validation_frame_legacy_aisc25](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/AISC25.tcl) | 2D, Disabled, Replay incomplete | — | Corotational, -order, -section, -transform |
| 94 | [gallery_validation_frame_legacy_aisc25_3d](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/AISC25_3D.tcl) | 3D, Static, Replay incomplete | — | PDelta, LoadControl, Plain, -section, -transform |
| 95 | [gallery_validation_frame_legacy_eigenframe_extra](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/EigenFrame.Extra.tcl) | 2D | — | Linear, -lMass, -mass |
| 96 | [gallery_validation_frame_legacy_portalframe2d](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/PortalFrame2d.tcl) | 2D, Static, Replay incomplete | — | Linear, LoadControl, Plain, -lMass, -mass |
| 97 | [gallery_validation_frame_legacy_test_beamsandsections2d](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/test_BeamsAndSections2D.tcl) | 2D, Static, Replay incomplete | — | Linear, LoadControl, Plain, -section |
| 98 | [gallery_validation_frame_legacy_test_beamsandsections3d](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/test_BeamsAndSections3D.tcl) | 3D, Static, Disabled, Replay incomplete | — | Linear, LoadControl, Plain, -section, -transform, -A, -G, -Iy, -Iz, -J, -torsion |
| 99 | [gallery_validation_frame_legacy_test_eigenframe](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/test_EigenFrame.tcl) | 2D | — | Linear, -lMass, -mass |
| 100 | [gallery_validation_frame_legacy_test_section](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/test_section.tcl) | Disabled, Replay incomplete | — | — |
| 101 | [gallery_validation_frame_legacy_test_shearbeam2d](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Legacy/test_ShearBeam2D.tcl) | 2D, Static, Replay incomplete | — | Linear, LoadControl, Plain, -constHinge, -section |
| 102 | [gallery_validation_frame_section_test_beamsandsections3d](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Section/test_BeamsAndSections3D.tcl) | 3D, Static, Disabled, Replay incomplete | — | Linear, LoadControl, Plain, -section, -transform, -A, -G, -Iy, -Iz, -J, -torsion |
| 103 | [gallery_validation_frame_section_test_section](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Frame/Section/test_section.tcl) | Disabled, Replay incomplete | — | — |
| 104 | [gallery_validation_plane_planestrain](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Plane/PlaneStrain.tcl) | 2D, Static, Transient | node_displacement | LoadControl, Newmark, Plain |
| 105 | [gallery_validation_plane_quadbending](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Plane/QuadBending.tcl) | 2D, Static, Replay incomplete | — | Plain |
| 106 | [gallery_validation_plane_quadbending_quad4](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Plane/QuadBending.tcl) | 2D, Static, Replay incomplete | — | Plain |
| 107 | [gallery_validation_plane_quadbending_quad8n](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Plane/QuadBending.tcl) | 2D, Static, Replay incomplete | — | Plain |
| 108 | [gallery_validation_shell_roof2x2](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Shell/roof2x2.tcl) | 3D, Static | node_displacement | LoadControl, Plain |
| 109 | [gallery_validation_shell_roof_4x4](../tests/fixtures/opensees/STAIRlabGallery/content/validation/Shell/roof-4x4.tcl) | 3D, Static | node_displacement | LoadControl, Plain |
| 110 | [megatall_smoke](../tests/validation/megatall_smoke/megatall_smoke.json) | 3D, staged, Disabled | drift, node_displacement, node_reaction | — |
| 111 | [opensees_centrifuge](../tests/fixtures/opensees/OpenSeesManual/Centrifuge/CentrifugeCapped.tcl) | 2D, Transient, Disabled | node_acceleration, node_displacement, node_velocity, quad_strain, quad_stress | Newmark, MultipleSupport, Plain, UniformExcitation, -dir, -mat |
| 112 | [opensees_example_2d_elastic_cantileaver_column](../tests/fixtures/opensees/OpenSeesExamplesBasic/time_history_analysis_of_a_2d_elastic_cantilever_column/Ex1a.Canti2D.EQ.modif.tcl) | 2D, Static, Transient | drift, element_force, node_displacement, node_reaction | Linear, LoadControl, Newmark, Plain, UniformExcitation |
| 113 | [opensees_example_basic_truss](../tests/fixtures/opensees/OpenSeesExamplesBasic/basic_truss_example/Truss.tcl) | 2D, Static | element_force, node_displacement | LoadControl, Plain |
| 114 | [opensees_example_calling_matlab](../tests/fixtures/opensees/OpenSeesExamplesPractical/calling_matlab_from_a_scipt/CallingMatlab.tcl) | Replay incomplete | — | — |
| 115 | [opensees_example_deep_foundation_subject_to_lateral_spreading](../tests/fixtures/opensees/OpenSeesExamplesPractical/deep_foundation_subject_to_lateral_spreading/lateralSpreadPile.tcl) | 3D, Static | element_force, node_displacement, node_reaction | Linear, LoadControl, Plain, -dir, -mat, -section |
| 116 | [opensees_example_effective_stress_column](../tests/fixtures/opensees/OpenSeesExamplesPractical/effective_stress_site_response_analysis_of_a_layered_soil_column/freeFieldEffective.tcl) | 2D, Transient, Disabled | node_acceleration, node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain, -dir, -mat |
| 117 | [opensees_example_effective_stress_slope](../tests/fixtures/opensees/OpenSeesExamplesPractical/dynamic_2d_effective_stress_analysis_of_slope/SlopeAnalysis2Deff.tcl) | 2D, Transient, Disabled | node_acceleration, node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain, -dir, -mat |
| 118 | [opensees_example_eigen_two_storey_one_bay_frame](../tests/fixtures/opensees/OpenSeesExamplesBasic/eigen_analysis_of_a_two_storey_one_bay_frame/EigenAnal_twoStoreyFrame1.tcl) | 2D | Node eigen 1, Node eigen 2 | Linear |
| 119 | [opensees_example_eigen_two_story_shear_frame](../tests/fixtures/opensees/OpenSeesExamplesBasic/eigen_analysis_of_a_two_story_shear_frame/EigenAnal_twoStoreyShearFrame7.tcl) | 2D, Static | Node eigen 1, Node eigen 2 | Linear, LoadControl |
| 120 | [opensees_example_elastic_frame](../tests/fixtures/opensees/OpenSeesExamplesBasic/elastic_frame_example/ElasticFrame.tcl) | 2D, Static | element_force | Linear, PDelta, LoadControl, Plain |
| 121 | [opensees_example_ex1a_canti2d_eq](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_1a_2d_elastic_cantilever_column/Ex1a.Canti2D.EQ.tcl) | 2D, Static, Transient | drift, element_deformation, element_force, node_displacement, node_reaction | Linear, LoadControl, Newmark, Plain, UniformExcitation |
| 122 | [opensees_example_ex1a_canti2d_push](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_1a_2d_elastic_cantilever_column/Ex1a.Canti2D.Push.tcl) | 2D, Static | drift, element_deformation, element_force, node_displacement, node_reaction | Linear, DisplacementControl, LoadControl, Plain |
| 123 | [opensees_example_ex1b_portal2d_eq](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_1b_elastic_portal_frame/Ex1b.Portal2D.EQ.tcl) | 2D, Static, Transient | drift, element_force, node_displacement, node_reaction | Linear, LoadControl, Newmark, Plain, UniformExcitation |
| 124 | [opensees_example_ex1b_portal2d_push](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_1b_elastic_portal_frame/Ex1b.Portal2D.Push.tcl) | 2D, Static | drift, element_force, node_displacement, node_reaction | Linear, DisplacementControl, LoadControl, Plain |
| 125 | [opensees_example_ex2a_canti2d_elasticelement_eq](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_2a_elastic_cantilever_column_with_variables/Ex2a.Canti2D.ElasticElement.EQ.tcl) | 2D, Static, Transient | drift, element_force, node_displacement, node_reaction | Linear, LoadControl, Newmark, Plain, UniformExcitation |
| 126 | [opensees_example_ex2a_canti2d_elasticelement_push](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_2a_elastic_cantilever_column_with_variables/Ex2a.Canti2D.ElasticElement.Push.tcl) | 2D, Static | drift, element_force, node_displacement, node_reaction | Linear, DisplacementControl, LoadControl, Plain |
| 127 | [opensees_example_ex2b_canti2d_inelasticsection_eq](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_2b_nonlinear_cantilever_column_uniaxial_inelastic_section/Ex2b.Canti2D.InelasticSection.EQ.tcl) | 2D, Static, Transient | drift, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Newmark, Plain, UniformExcitation |
| 128 | [opensees_example_ex2b_canti2d_inelasticsection_push](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_2b_nonlinear_cantilever_column_uniaxial_inelastic_section/Ex2b.Canti2D.InelasticSection.Push.tcl) | 2D, Static | drift, node_displacement, node_reaction, section_deformation, section_force | Linear, DisplacementControl, LoadControl, Plain |
| 129 | [opensees_example_ex2c_canti2d_inelastic_fiber](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_2c_nonlinear_cantilever_column_inelastic_uniaxial_materials_in_fiber_section/Ex2c.Canti2D.InelasticFiberSection.EQ.tcl) | 2D, Static, Transient | drift, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Newmark, Plain, UniformExcitation |
| 130 | [opensees_example_ex2c_canti2d_inelasticfibersection_push](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_2c_nonlinear_cantilever_column_inelastic_uniaxial_materials_in_fiber_section/Ex2c.Canti2D.InelasticFiberSection.Push.tcl) | 2D, Static, Step | drift, element_force, node_displacement, node_reaction, section_deformation, section_force | Linear, DisplacementControl, LoadControl, Plain |
| 131 | [opensees_example_ex3_canti2d_build_elasticelement](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_3_cantilever_column_with_units/Ex3.Canti2D.build.ElasticElement.tcl) | 2D, Static | drift, element_force, node_displacement, node_reaction | Linear, LoadControl, Plain |
| 132 | [opensees_example_ex3_canti2d_build_inelasticfibersection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_3_cantilever_column_with_units/Ex3.Canti2D.build.InelasticFiberSection.tcl) | 2D, Static | drift, element_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 133 | [opensees_example_ex3_canti2d_build_inelasticsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_3_cantilever_column_with_units/Ex3.Canti2D.build.InelasticSection.tcl) | 2D, Static | drift, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 134 | [opensees_example_ex4_portal2d_build_elasticelement](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_4_portal_frame/Ex4.Portal2D.build.ElasticElement.tcl) | 2D, Static | drift, element_force, node_displacement, node_reaction | Linear, LoadControl, Plain |
| 135 | [opensees_example_ex4_portal2d_build_inelasticfibersection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_4_portal_frame/Ex4.Portal2D.build.InelasticFiberSection.tcl) | 2D, Static | drift, element_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 136 | [opensees_example_ex4_portal2d_build_inelasticsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_4_portal_frame/Ex4.Portal2D.build.InelasticSection.tcl) | 2D, Static | drift, element_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 137 | [opensees_example_ex5_frame2d_build_elasticsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_5_2d_frame_3_story_3_bay_reinforced_concrete_section_steel_w_section/Ex5.Frame2D.build.ElasticSection.tcl) | 2D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 138 | [opensees_example_ex5_frame2d_build_inelasticfiberrcsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_5_2d_frame_3_story_3_bay_reinforced_concrete_section_steel_w_section/Ex5.Frame2D.build.InelasticFiberRCSection.tcl) | 2D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 139 | [opensees_example_ex5_frame2d_build_inelasticfiberwsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_5_2d_frame_3_story_3_bay_reinforced_concrete_section_steel_w_section/Ex5.Frame2D.build.InelasticFiberWSection.tcl) | 2D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 140 | [opensees_example_ex5_frame2d_build_inelasticsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_5_2d_frame_3_story_3_bay_reinforced_concrete_section_steel_w_section/Ex5.Frame2D.build.InelasticSection.tcl) | 2D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 141 | [opensees_example_ex6_genericframe2d_build_elasticsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_6_generic_2d_frame_n_story_n_bay_reinforced_concrete_section_steel_w_section/Ex6.genericFrame2D.build.ElasticSection.tcl) | 2D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 142 | [opensees_example_ex6_genericframe2d_build_inelasticfiberrcsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_6_generic_2d_frame_n_story_n_bay_reinforced_concrete_section_steel_w_section/Ex6.genericFrame2D.build.InelasticFiberRCSection.tcl) | 2D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 143 | [opensees_example_ex6_genericframe2d_build_inelasticfiberwsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_6_generic_2d_frame_n_story_n_bay_reinforced_concrete_section_steel_w_section/Ex6.genericFrame2D.build.InelasticFiberWSection.tcl) | 2D, Replay incomplete | — | — |
| 144 | [opensees_example_ex6_genericframe2d_build_inelasticsection](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_6_generic_2d_frame_n_story_n_bay_reinforced_concrete_section_steel_w_section/Ex6.genericFrame2D.build.InelasticSection.tcl) | 2D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain |
| 145 | [opensees_example_ex7_frame3d_build_rcsec](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_7_3d_frame_3_story_3_bayx_3_bayz_reinforced_concrete_section_steel_w_section/Ex7.Frame3D.build.RCsec.tcl) | 3D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain, -section |
| 146 | [opensees_example_ex7_frame3d_build_wsec](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_7_3d_frame_3_story_3_bayx_3_bayz_reinforced_concrete_section_steel_w_section/Ex7.Frame3D.build.Wsec.tcl) | 3D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain, -section |
| 147 | [opensees_example_ex8_genericframe3d_build_rcsec](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_8_generic_3d_frame_nstory_nbayx_nbayz_reinforced_concrete_section_steel_w_section/Ex8.genericFrame3D.build.RCsec.tcl) | 3D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain, -section |
| 148 | [opensees_example_ex8_genericframe3d_build_wsec](../tests/fixtures/opensees/OpenSeesExamplesAdvanced/opensees_example_8_generic_3d_frame_nstory_nbayx_nbayz_reinforced_concrete_section_steel_w_section/Ex8.genericFrame3D.build.Wsec.tcl) | 3D, Static | drift, element_local_force, node_displacement, node_reaction, section_deformation, section_force | Linear, LoadControl, Plain, -section |
| 149 | [opensees_example_excavation](../tests/fixtures/opensees/OpenSeesExamplesPractical/excavation_supported_by_cantilevered_sheet_pile_wall/Excavation.tcl) | 2D, Static, Disabled | contact_friction_force, contact_primary_force, contact_scalar_force, contact_secondary_force, element_force, node_displacement, quad_stress | Linear, LoadControl |
| 150 | [opensees_example_laterally_loaded_pile_foundation](../tests/fixtures/opensees/OpenSeesExamplesPractical/laterally_loaded_pile_foundation/StaticBNWFpile.tcl) | 3D, Static | element_force, node_displacement, node_reaction | Linear, LoadControl, Plain, -dir, -mat, -section |
| 151 | [opensees_example_moment_curvature](../tests/fixtures/opensees/OpenSeesExamplesBasic/moment_curvature_example/MomentCurvature.tcl) | 2D, Static | node_displacement | DisplacementControl, LoadControl, Plain |
| 152 | [opensees_example_mrf_dynamic_concentrated](../tests/fixtures/opensees/OpenSeesExamplesPractical/dynamic_analysis_of_2_story_moment_frame/MRF_2Story_Concentrated.tcl) | 2D, Replay incomplete | — | PDelta |
| 153 | [opensees_example_mrf_panel_zone_pushover](../tests/fixtures/opensees/OpenSeesExamplesPractical/pushover_and_dynamic_analyses_of_2_story_moment_frame_with_panel_zones_and_rbs/MRF_2Story_Concentrated_PanelZone.tcl) | 2D, Replay incomplete | — | PDelta |
| 154 | [opensees_example_mrf_pushover_concentrated](../tests/fixtures/opensees/OpenSeesExamplesPractical/pushover_analysis_of_2_story_moment_frame/pushover_concentrated.tcl) | 2D, Replay incomplete | — | PDelta |
| 155 | [opensees_example_mrf_pushover_distributed](../tests/fixtures/opensees/OpenSeesExamplesPractical/pushover_analysis_of_2_story_moment_frame/pushover_distributed.tcl) | 2D, Replay incomplete | — | PDelta, -dir, -mat |
| 156 | [opensees_example_one_dimensional_consolidation](../tests/fixtures/opensees/OpenSeesExamplesPractical/one_dimensional_consolidation/1Dconsolidation.tcl) | 2D, Transient | node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain |
| 157 | [opensees_example_rc_frame_earthquake](../tests/fixtures/opensees/OpenSeesExamplesBasic/reinforced_concrete_frame_earthquake_analysis/RCFrameEarthquake.tcl) | 2D, Static, Replay incomplete | — | Linear, PDelta, LoadControl, Plain |
| 158 | [opensees_example_rc_frame_gravity](../tests/fixtures/opensees/OpenSeesExamplesBasic/reinforced_concrete_frame_gravity_analysis/RCFrameGravity.tcl) | 2D, Static | — | Linear, PDelta, LoadControl, Plain |
| 159 | [opensees_example_rc_frame_pushover](../tests/fixtures/opensees/OpenSeesExamplesBasic/reinforced_concrete_frame_pushover_analysis/RCFramePushover.tcl) | 2D, Static | envelope_element_force, node_displacement | Linear, PDelta, DisplacementControl, LoadControl, Plain |
| 160 | [opensees_example_rigid_diaphragm_consequences](../tests/fixtures/opensees/OpenSeesExamplesPractical/rigid_diaphragm_consequences/RigidDiaphragmConsequences.tcl) | 2D, Static, Replay incomplete | — | Linear, DisplacementControl, LoadControl, Plain |
| 161 | [opensees_example_scbf_3d](../tests/fixtures/opensees/OpenSeesExamplesPractical/scbf_model/SCBF-3Dmodel/SCBF_3D.tcl) | 3D, Static, Disabled, Replay incomplete | — | Corotational, PDelta, LoadControl, Plain, -dir, -iter, -mat, -orient, -E0, -m, -max, -min, -section |
| 162 | [opensees_example_shear_frame_viscous_damper](../tests/fixtures/opensees/OpenSeesExamplesPractical/dynamic_analyses_of_1_story_moment_frame_with_viscous_dampers/ShearFrameVD.tcl) | 2D, Transient, Disabled | element_deformation, element_force, element_local_force, node_acceleration, node_displacement, node_reaction | Linear, Newmark, UniformExcitation, -dir, -mat |
| 163 | [opensees_example_simply_supported_beam_solid](../tests/fixtures/opensees/OpenSeesExamplesBasic/simply_supported_beam_modeled_with_two_dimensional_solid_elements/Example6_4.tcl) | 2D, Static, Transient | node_displacement | LoadControl, Newmark, Plain |
| 164 | [opensees_example_sloping_ground_3d](../tests/fixtures/opensees/OpenSeesExamplesPractical/three_dimensional_site_response_analysis_of_sloping_ground/freeField3D.tcl) | 3D, Transient, Disabled | node_acceleration, node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain, -dir, -mat |
| 165 | [opensees_example_total_stress_depend](../tests/fixtures/opensees/OpenSeesExamplesPractical/site_response_analysis_of_a_layered_soil_column_total_stress_analysis/siteResponseAnalysis/freeFieldDepend.tcl) | 2D, Transient, Disabled, Step | node_acceleration, node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain, -dir, -mat |
| 166 | [opensees_example_total_stress_depend_envelope](../tests/fixtures/opensees/OpenSeesExamplesPractical/site_response_analysis_of_a_layered_soil_column_total_stress_analysis/siteResponseAnalysis/freeFieldDepend.tcl) | 2D, Transient, Disabled | node_acceleration, node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain, -dir, -mat |
| 167 | [opensees_example_total_stress_independ](../tests/fixtures/opensees/OpenSeesExamplesPractical/site_response_analysis_of_a_layered_soil_column_total_stress_analysis/siteResponseAnalysis/freeFieldIndepend.tcl) | 2D, Transient | node_acceleration, node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain, -dir, -mat |
| 168 | [opensees_example_total_stress_single](../tests/fixtures/opensees/OpenSeesExamplesPractical/site_response_analysis_of_a_layered_soil_column_total_stress_analysis/siteResponseAnalysis/freeFieldSingle.tcl) | 2D, Transient | node_acceleration, node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain, -dir, -mat |
| 169 | [opensees_megatall_building_model1_dynamiccpu (JSON)](../tests/validation/opensees_megatall_building_model1_dynamiccpu/megatall_smoke.json) | 3D, staged, Disabled | drift, node_displacement, node_reaction | — |
| 170 | [opensees_quad_up](../tests/fixtures/opensees/StrutSoil/quad_up/quad_up.tcl) | 2D, Transient | node_displacement, node_velocity, quad_stress | Newmark, MultipleSupport, Plain, UniformExcitation |
| 171 | [opensees_source_arc_length_01](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/ArcLength01.tcl) | 2D, Static, Step | — | Linear, LoadControl, Plain |
| 172 | [opensees_source_arc_length_01_continuation](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/ArcLength01.tcl) | 2D, Static, Step | — | Linear, LoadControl, Plain |
| 173 | [opensees_source_bending_quad9n](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/bending_quad9n.tcl) | 2D, Static, Replay incomplete, Step | — | Plain |
| 174 | [opensees_source_concrete_panel](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/ConcretePanel.tcl) | 3D, Disabled, Replay incomplete, Step | — | — |
| 175 | [opensees_source_coupled_zero_length](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/coupledZeroLength.tcl) | 3D, Static, Step | Node disp | LoadControl, Plain |
| 176 | [opensees_source_cross_anisotropic_elastic](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/CrossAnisotropicElastic.tcl) | 3D, Static, Disabled, Step | — | HSConstraint, Plain |
| 177 | [opensees_source_example_1_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example1.1.tcl) | 2D, Static, Replay incomplete, Step | Node disp | LoadControl, Plain |
| 178 | [opensees_source_example_2_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example2.1.tcl) | 2D, Static, Step | node_displacement | DisplacementControl, LoadControl, Plain |
| 179 | [opensees_source_example_3_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example3.1.tcl) | 2D, Static, Step | — | Corotational, Linear, LoadControl, Plain |
| 180 | [opensees_source_example_3_2](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example3.2.tcl) | 2D, Static, Step | envelope_element_local_force, node_displacement | Corotational, Linear, DisplacementControl, LoadControl, Plain |
| 181 | [opensees_source_example_3_3](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example3.3.tcl) | 2D, Static, Transient, Step | envelope_node_acceleration, envelope_node_displacement, section_deformation, section_force | Corotational, Linear, LoadControl, Newmark, Plain, UniformExcitation |
| 182 | [opensees_source_example_4_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example4.1.tcl) | Replay incomplete, Step | — | — |
| 183 | [opensees_source_example_5_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example5.1.tcl) | 3D, Transient, Step | node_displacement | Linear, Newmark, Plain, UniformExcitation, -GJ |
| 184 | [opensees_source_example_6_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example6.1.tcl) | 2D, Static, Transient, Step | node_displacement | LoadControl, Newmark, Plain |
| 185 | [opensees_source_example_8_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example8.1.tcl) | 3D, Static, Transient, Step | node_displacement, quad_strain | LoadControl, Newmark, Plain |
| 186 | [opensees_source_frame](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Frame.tcl) | 2D, Static, Disabled, Step | — | Corotational, Linear, LoadControl, Plain |
| 187 | [opensees_source_legacy_example1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/example1.tcl) | 2D, Static, Replay incomplete, Step | Node disp | LoadControl, Plain |
| 188 | [opensees_source_legacy_example2](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/example2.tcl) | 2D, Replay incomplete, Step | — | LoadControl, Plain |
| 189 | [opensees_source_legacy_example3](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/example3.tcl) | 2D, Replay incomplete, Step | — | LoadControl, Plain, -dir, -mat, -orient |
| 190 | [opensees_source_patchtri31p](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/patchtri31p.tcl) | 2D, Static, Step | node_displacement | LoadControl, Plain |
| 191 | [opensees_source_quad_3d](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Quad3d.tcl) | 3D, Static, Transient, Step | — | LoadControl, Newmark, Plain |
| 192 | [opensees_source_rc_frame_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/RCFrame1.tcl) | 2D, Static, Step | node_displacement, section_deformation | Linear, DisplacementControl, LoadControl, Plain |
| 193 | [opensees_source_rc_frame_2](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/RCFrame2.tcl) | 2D, Static, Step | node_displacement | Linear, LoadControl, Plain |
| 194 | [opensees_source_rc_frame_3](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/RCFrame3.tcl) | 2D, Static, Step | — | Linear, LoadControl, Plain |
| 195 | [opensees_source_rc_frame_4](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/RCFrame4.tcl) | 2D, Transient, Step | node_displacement | Linear, Newmark, UniformExcitation |
| 196 | [opensees_source_rc_frame_5](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/RCFrame5.tcl) | 2D, Transient, Step | node_displacement | Linear, Newmark, UniformExcitation |
| 197 | [opensees_source_regression_example_3_1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExamplesForTesting/Test.Example3.1.ops) | 2D, Static, Replay incomplete, Step | Node 3 | Linear, LoadControl, Plain |
| 198 | [opensees_source_regression_rc_frame_3](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExamplesForTesting/Test.RCFrame3.ops) | 2D, Static, Step | — | Linear, LoadControl, Plain |
| 199 | [opensees_source_rigid](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Rigid.tcl) | 2D, Static, Replay incomplete, Step | — | Linear, DisplacementControl, LoadControl, Plain |
| 200 | [opensees_source_rigid_frame_3d](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/RigidFrame3D.tcl) | 3D, Disabled, Replay incomplete, Step | — | Linear, -section |
| 201 | [opensees_source_time_series](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/TimeSeriesTest.tcl) | 2D, Replay incomplete, Step | — | — |
| 202 | [opensees_source_truss1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/truss1.tcl) | 2D, Static, Step | element_basic_force, node_displacement | LoadControl, Plain |
| 203 | [opensees_source_verification_aisc25](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/AISC25.tcl) | 2D, Static, Replay incomplete, Step | — | PDelta, LoadControl, Plain |
| 204 | [opensees_source_verification_eigen_frame](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/EigenFrame.tcl) | 2D, Step | — | Linear, -lMass, -mass |
| 205 | [opensees_source_verification_eigen_frame_extra](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/EigenFrame.Extra.tcl) | 2D, Step | — | Linear, -lMass, -mass |
| 206 | [opensees_source_verification_hysteretic_asym](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/test-HystereticAsym.tcl) | 2D, Replay incomplete, Step | Element strain, Element stress, Node disp, Node reaction | — |
| 207 | [opensees_source_verification_hysteretic_smooth](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/test-HystereticSmooth.tcl) | 2D, Replay incomplete, Step | Element strain, Element stress, Node disp, Node reaction | — |
| 208 | [opensees_source_verification_mdof_modal](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/mdofModal.tcl) | 1D, Transient, Replay incomplete, Step | Node disp | Newmark, Plain, -dir, -doRayleigh, -mat |
| 209 | [opensees_source_verification_newmark_integrator](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/NewmarkIntegrator.tcl) | 1D, Transient, Replay incomplete, Step | — | Newmark, Plain, -dir, -mat |
| 210 | [opensees_source_verification_pinched_cylinder](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 211 | [opensees_source_verification_pinched_cylinder_dkgq_16](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 212 | [opensees_source_verification_pinched_cylinder_dkgq_32](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 213 | [opensees_source_verification_pinched_cylinder_dkgq_4](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 214 | [opensees_source_verification_pinched_cylinder_mitc4_16](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 215 | [opensees_source_verification_pinched_cylinder_mitc4_32](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 216 | [opensees_source_verification_pinched_cylinder_nldkgq_16](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 217 | [opensees_source_verification_pinched_cylinder_nldkgq_32](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 218 | [opensees_source_verification_pinched_cylinder_nldkgq_4](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PinchedCylinder.tcl) | 3D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 219 | [opensees_source_verification_planar_shear_wall](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PlanarShearWall.tcl) | 2D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 220 | [opensees_source_verification_planar_truss](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PlanarTruss.tcl) | 2D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 221 | [opensees_source_verification_planar_truss_elastic](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PlanarTruss.tcl) | 2D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 222 | [opensees_source_verification_planar_truss_elastic_pp](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PlanarTruss.tcl) | 2D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 223 | [opensees_source_verification_planar_truss_extra](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PlanarTruss.Extra.tcl) | 2D, Static, Replay incomplete, Step | — | LoadControl, Plain |
| 224 | [opensees_source_verification_portal_frame_2d](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/PortalFrame2d.tcl) | 2D, Replay incomplete, Step | — | Linear, -mass |
| 225 | [opensees_source_verification_ratchet_test](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/RatchetTest.tcl) | 1D, Static, Reversing displacement, Step | node_displacement | DisplacementControl, Plain, -dir, -mat |
| 226 | [opensees_source_verification_sdof_transient](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/sdofTransient.tcl) | 1D, Transient, Replay incomplete, Step | — | Newmark, Plain, -dir, -mat |
| 227 | [opensees_source_verification_small_eigen](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/verification/SmallEigen.tcl) | 1D, Step | — | -dir, -mat |
| 228 | [opensees_ssp_brick_up](../tests/fixtures/opensees/StrutSoil/ssp_brick_up/ssp_brick_up.tcl) | 3D, Transient | node_displacement, node_velocity, quad_stress | Newmark, Plain |
| 229 | [opensees_wall_sfi_mvlem_five_story](../tests/fixtures/opensees/OpenSeesWallExamples/SFI_MVLEM_FiveStory/Dynamic.tcl) | 2D, Static, Disabled, Replay incomplete | Drift 2, Element Curvature, Element ShearDef, Element deformation, Element force, Element globalForce, Element panel_strain, Element panel_stress, Element panel_stress_concrete, Element panel_stress_steel, Element strain_stress_concrete1, Element strain_stress_concrete2, Element strain_stress_steelX, Element strain_stress_steelY, Node disp, Node reaction | Linear, LoadControl, Plain, -dir, -mat, -thick, -width |
| 230 | [opensees_wall_sfi_mvlem_rw_a15_p10_s78](../tests/fixtures/opensees/OpenSeesWallExamples/SFI_MVLEM_RW_A15_P10_S78/dispControl.tcl) | 2D, Static, Disabled, Reversing displacement | element_force, node_displacement, sfi_wall_response | DisplacementControl, LoadControl, Plain, -mat, -thick, -width, -GapClose |
| 231 | [relative_disp_incr_transient_retry](../tests/validation/relative_disp_incr_transient_retry/relative_disp_incr_transient_retry.json) | 2D, staged | element_force, node_displacement | — |
| 232 | [rigid_diaphragm_columns_uniform_excitation](../tests/validation/rigid_diaphragm_columns_uniform_excitation/rigid_diaphragm_columns_uniform_excitation.json) | 3D, transient_nonlinear | node_displacement, node_reaction | — |
| 233 | [steel01_truss_bilinear](../tests/validation/steel01_truss_bilinear/steel01_truss_bilinear.json) | 2D, static_nonlinear | node_displacement | — |
| 234 | [steel01_truss_bilinear_superlu](../tests/validation/steel01_truss_bilinear_superlu/steel01_truss_bilinear_superlu.json) | 2D, static_nonlinear | node_displacement | — |
| 235 | [steel01_truss_transient_modified_newton_benchmark](../tests/validation/steel01_truss_transient_modified_newton_benchmark/steel01_truss_transient_modified_newton_benchmark.json) | 2D, transient_nonlinear | element_force, node_displacement | — |
| 236 | [steel02_truss_bauschinger](../tests/validation/steel02_truss_bauschinger/steel02_truss_bauschinger.json) | 2D, static_nonlinear | node_displacement | — |
| 237 | [strut_concrete_s_cyclic_wall](../tests/fixtures/opensees/strut_concrete_s_cyclic_wall/wall.tcl) | 3D, Static | node_displacement, node_reaction | LoadControl, Plain |
| 238 | [strut_parity_analysis_algo_bfgs](../tests/fixtures/strut_parity/analysis_bfgs_displacement.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 239 | [strut_parity_analysis_algo_bfgs_newmark](../tests/fixtures/strut_parity/analysis_bfgs_newmark.tcl) | 2D, Transient, Step | element_force, node_displacement | Newmark, Plain, -dir, -mat |
| 240 | [strut_parity_analysis_algo_broyden](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 241 | [strut_parity_analysis_algo_broyden_count_one](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 242 | [strut_parity_analysis_algo_krylov_newton](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 243 | [strut_parity_analysis_algo_modified_newton_initial](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 244 | [strut_parity_analysis_algo_newton](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 245 | [strut_parity_analysis_algo_newton_linesearch](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 246 | [strut_parity_analysis_arc_length](../tests/fixtures/strut_parity/analysis_arc_length_snap_through.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 247 | [strut_parity_analysis_arc_length1](../tests/fixtures/strut_parity/analysis_arc_length_snap_through.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 248 | [strut_parity_analysis_arc_length1_line_search](../tests/fixtures/strut_parity/analysis_arc_length_snap_through.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 249 | [strut_parity_analysis_arc_length1_line_search_probe](../tests/fixtures/strut_parity/analysis_arc_length_snap_through.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 250 | [strut_parity_analysis_arc_length1_modified_newton](../tests/fixtures/strut_parity/analysis_arc_length_snap_through.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 251 | [strut_parity_analysis_arc_length_line_search](../tests/fixtures/strut_parity/analysis_arc_length_snap_through.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 252 | [strut_parity_analysis_arc_length_modified_newton](../tests/fixtures/strut_parity/analysis_arc_length_snap_through.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 253 | [strut_parity_analysis_bfgs_secant_static](../tests/fixtures/strut_parity/analysis_bfgs_secant_static.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 254 | [strut_parity_analysis_convergence_static](../tests/fixtures/strut_parity/analysis_convergence_static.tcl) | 2D, Static, Step | element_force, node_displacement | LoadControl, Plain, -dir, -mat |
| 255 | [strut_parity_analysis_convergence_transient](../tests/fixtures/strut_parity/analysis_convergence_transient.tcl) | 2D, Transient, Step | element_force, node_displacement | Newmark, Plain, -dir, -mat |
| 256 | [strut_parity_analysis_displacement_control_adaptive](../tests/fixtures/strut_parity/analysis_adaptive_static_controls.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 257 | [strut_parity_analysis_displacement_control_initial](../tests/fixtures/strut_parity/analysis_adaptive_static_controls.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 258 | [strut_parity_analysis_displacement_control_initial_batch](../tests/fixtures/strut_parity/analysis_adaptive_static_controls.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 259 | [strut_parity_analysis_eq_path_1](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 260 | [strut_parity_analysis_eq_path_2](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 261 | [strut_parity_analysis_eq_path_3](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 262 | [strut_parity_analysis_eq_path_4](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 263 | [strut_parity_analysis_eq_path_5](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 264 | [strut_parity_analysis_eq_path_6](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 265 | [strut_parity_analysis_eq_path_7](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 266 | [strut_parity_analysis_eq_path_8](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 267 | [strut_parity_analysis_eq_path_9](../tests/fixtures/strut_parity/analysis_eq_path.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 268 | [strut_parity_analysis_express_newton_transient](../tests/fixtures/strut_parity/analysis_express_newton_transient.tcl) | 2D, Transient, Step | element_force, node_displacement | Newmark, Plain, -dir, -mat |
| 269 | [strut_parity_analysis_hsconstraint](../tests/fixtures/strut_parity/analysis_hsconstraint.tcl) | 2D, Static, Step | element_force, node_displacement, node_reaction | PDelta, HSConstraint, LoadControl, Plain, -dir, -mat |
| 270 | [strut_parity_analysis_lagrange_equaldof](../tests/fixtures/strut_parity/analysis_lagrange_equaldof.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | Linear, PDelta, DisplacementControl, LoadControl, Plain |
| 271 | [strut_parity_analysis_line_search_static](../tests/fixtures/strut_parity/analysis_line_search_static.tcl) | 2D, Static, Step | element_force, node_displacement | LoadControl, Plain, -dir, -mat |
| 272 | [strut_parity_analysis_line_search_transient](../tests/fixtures/strut_parity/analysis_line_search_transient.tcl) | 2D, Transient, Step | element_force, node_displacement | Newmark, Plain, -dir, -mat |
| 273 | [strut_parity_analysis_load_control_adaptive](../tests/fixtures/strut_parity/analysis_adaptive_static_controls.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 274 | [strut_parity_analysis_min_unbal_disp_norm](../tests/fixtures/strut_parity/analysis_min_unbal_disp_norm.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 275 | [strut_parity_analysis_min_unbal_disp_norm_det](../tests/fixtures/strut_parity/analysis_min_unbal_disp_norm.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 276 | [strut_parity_analysis_min_unbal_disp_norm_det_band_general](../tests/fixtures/strut_parity/analysis_min_unbal_disp_norm.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 277 | [strut_parity_analysis_min_unbal_disp_norm_det_batch](../tests/fixtures/strut_parity/analysis_min_unbal_disp_norm.tcl) | 2D, Replay incomplete, Step | Element force, Node disp | Plain |
| 278 | [strut_parity_analysis_modal_damping_single_ratio](../tests/fixtures/strut_parity/analysis_modal_damping_single_ratio.tcl) | 2D, Transient, Step | node_displacement | Newmark, Plain, -dir, -mat |
| 279 | [strut_parity_analysis_modal_eigen_3d](../tests/fixtures/strut_parity/analysis_modal_eigen_3d.tcl) | 3D, Transient, Step | node_displacement, node_reaction | Linear, Newmark, Plain |
| 280 | [strut_parity_analysis_multiple_plain_static](../tests/fixtures/strut_parity/analysis_multiple_plain_static.tcl) | 2D, Static, Step | element_force, node_displacement, node_reaction | Linear, LoadControl, Plain |
| 281 | [strut_parity_analysis_multiple_plain_transient](../tests/fixtures/strut_parity/analysis_multiple_plain_transient.tcl) | 2D, Transient, Step | element_force, node_displacement | Linear, Newmark, Plain |
| 282 | [strut_parity_analysis_newton_hall_m_static](../tests/fixtures/strut_parity/analysis_newton_hall_m_static.tcl) | 2D, Static, Step | element_force, node_displacement | LoadControl, Plain, -dir, -mat |
| 283 | [strut_parity_analysis_newton_hall_m_transient](../tests/fixtures/strut_parity/analysis_newton_hall_m_transient.tcl) | 2D, Transient, Step | element_force, node_displacement | Newmark, Plain, -dir, -mat |
| 284 | [strut_parity_analysis_penalty_equaldof](../tests/fixtures/strut_parity/analysis_penalty_equaldof.tcl) | 2D, Static, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | Linear, PDelta, LoadControl, Plain |
| 285 | [strut_parity_analysis_periodic_newton_transient](../tests/fixtures/strut_parity/analysis_periodic_newton_transient.tcl) | 2D, Transient, Step | element_force, node_displacement | Newmark, Plain, -dir, -mat |
| 286 | [strut_parity_analysis_raphson_newton_static](../tests/fixtures/strut_parity/analysis_raphson_newton_static.tcl) | 2D, Static, Step | element_force, node_displacement | LoadControl, Plain, -dir, -mat |
| 287 | [strut_parity_analysis_secant_newton_static](../tests/fixtures/strut_parity/analysis_secant_newton_static.tcl) | 2D, Static, Step | element_force, node_displacement | LoadControl, Plain, -dir, -mat |
| 288 | [strut_parity_analysis_secant_newton_transient](../tests/fixtures/strut_parity/analysis_secant_newton_transient.tcl) | 2D, Transient, Step | element_force, node_displacement | Newmark, Plain, -dir, -mat |
| 289 | [strut_parity_analysis_test_energy_incr](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 290 | [strut_parity_analysis_test_norm_unbalance](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 291 | [strut_parity_analysis_test_rel_norm_disp_incr](../tests/fixtures/strut_parity/analysis_nonlinear_benchmark.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 292 | [strut_parity_analysis_transient_rayleigh_multisupport](../tests/fixtures/strut_parity/analysis_transient_rayleigh_multisupport.tcl) | 2D, Static, Transient, Step | element_force, node_acceleration, node_displacement, node_reaction, node_velocity, section_deformation, section_force | Linear, PDelta, LoadControl, Newmark, MultipleSupport, Plain |
| 293 | [strut_parity_elem_asd_embedded_node_tetra_pressure](../tests/fixtures/strut_parity/elem_asd_embedded_node_tetra_pressure.tcl) | 3D, Static, Step | element_force, node_displacement | LoadControl, Plain, -K, -KP, -p |
| 294 | [strut_parity_elem_asd_embedded_node_tetra_rot](../tests/fixtures/strut_parity/elem_asd_embedded_node_tetra_rot.tcl) | 3D, Static, Step | element_force, node_displacement | LoadControl, Plain, -K, -rot |
| 295 | [strut_parity_elem_asd_embedded_node_triangle_displacement](../tests/fixtures/strut_parity/elem_asd_embedded_node_triangle_displacement.tcl) | 3D, Transient, Step | element_force, node_displacement | Newmark, Plain, -K |
| 296 | [strut_parity_elem_asd_embedded_node_triangle_pressure](../tests/fixtures/strut_parity/elem_asd_embedded_node_triangle_pressure.tcl) | 2D, Static, Step | element_force, node_displacement | LoadControl, Plain, -K, -p |
| 297 | [strut_parity_elem_asd_embedded_node_triangle_rot](../tests/fixtures/strut_parity/elem_asd_embedded_node_triangle_rot.tcl) | 2D, Static, Step | element_force, node_displacement | LoadControl, Plain, -K, -rot |
| 298 | [strut_parity_elem_asd_embedded_node_triangle_spatial](../tests/fixtures/strut_parity/elem_asd_embedded_node_triangle_spatial.tcl) | 3D, Static, Step | element_force, node_displacement | LoadControl, Plain, -K, -rot |
| 299 | [strut_parity_elem_asd_embedded_node_triangle_spatial_pressure](../tests/fixtures/strut_parity/elem_asd_embedded_node_triangle_spatial_pressure.tcl) | 3D, Transient, Step | element_force, node_displacement | Newmark, Plain, -K, -KP, -p |
| 300 | [strut_parity_elem_beam_column_joint_2d](../tests/fixtures/strut_parity/elem_beam_column_joint_2d.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Plain |
| 301 | [strut_parity_elem_beam_column_joint_3d](../tests/fixtures/strut_parity/elem_beam_column_joint_3d.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Plain |
| 302 | [strut_parity_elem_beam_column_joint_fallback_3d](../tests/fixtures/strut_parity/elem_beam_column_joint_fallback_3d.tcl) | 3D, Static, Reversing displacement, Step | continuum_response, node_displacement, node_reaction | DisplacementControl, Plain |
| 303 | [strut_parity_elem_beam_column_joint_recorders_2d](../tests/fixtures/strut_parity/elem_beam_column_joint_recorders_2d.tcl) | 2D, Static, Reversing displacement, Step | continuum_response, node_displacement, node_reaction | DisplacementControl, Plain |
| 304 | [strut_parity_elem_beam_column_joint_recorders_3d](../tests/fixtures/strut_parity/elem_beam_column_joint_recorders_3d.tcl) | 3D, Static, Reversing displacement, Step | continuum_response, node_displacement, node_reaction | DisplacementControl, Plain |
| 305 | [strut_parity_elem_beam_with_hinges](../tests/fixtures/strut_parity/elem_beam_with_hinges.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 306 | [strut_parity_elem_bearing_local_iteration_retry](../tests/fixtures/strut_parity/elem_bearing_local_iteration_retry.tcl) | 2D, Static, Replay incomplete, Step | Element basicForce, Element force, Node disp | LoadControl, Plain, -Mz, -P, -iter |
| 307 | [strut_parity_elem_catenary_cable](../tests/fixtures/strut_parity/elem_catenary_cable.tcl) | 3D, Static, Step | element_force, node_displacement, node_reaction | LoadControl, Plain |
| 308 | [strut_parity_elem_corot_truss_large_rot](../tests/fixtures/strut_parity/elem_corot_truss_large_rot.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement, node_reaction | DisplacementControl, Plain |
| 309 | [strut_parity_elem_coupled_zerolength](../tests/fixtures/strut_parity/elem_coupled_zerolength.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction | DisplacementControl, LoadControl, Plain |
| 310 | [strut_parity_elem_disp_beam3d_biaxial](../tests/fixtures/strut_parity/elem_disp_beam3d_biaxial.tcl) | 3D, Static, Step | section_deformation, section_force | Linear, LoadControl, Plain, -GJ |
| 311 | [strut_parity_elem_elastic_beam2d_corot](../tests/fixtures/strut_parity/elem_elastic_beam2d_corot.tcl) | 2D, Static, Step | element_force, element_local_force | Corotational, LoadControl, Plain |
| 312 | [strut_parity_elem_elastic_beam3d_corot](../tests/fixtures/strut_parity/elem_elastic_beam3d_corot.tcl) | 3D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, node_reaction | Corotational, DisplacementControl, LoadControl, Plain |
| 313 | [strut_parity_elem_elastic_force_beam_column_2d](../tests/fixtures/strut_parity/elem_elastic_force_beam_column_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, DisplacementControl, LoadControl, Plain |
| 314 | [strut_parity_elem_elastic_force_beam_column_3d](../tests/fixtures/strut_parity/elem_elastic_force_beam_column_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain |
| 315 | [strut_parity_elem_elastic_force_beam_column_mass](../tests/fixtures/strut_parity/elem_elastic_force_beam_column_mass.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement | Linear, Newmark, UniformExcitation, -cmass, -mass |
| 316 | [strut_parity_elem_elastic_force_beam_column_sections_2d](../tests/fixtures/strut_parity/elem_elastic_force_beam_column_sections_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Trapezoidal, DisplacementControl, LoadControl, Plain |
| 317 | [strut_parity_elem_elastic_force_beam_column_sections_3d](../tests/fixtures/strut_parity/elem_elastic_force_beam_column_sections_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, HingeRadauTwo, DisplacementControl, LoadControl, Plain, -GJ |
| 318 | [strut_parity_elem_elastic_timoshenko_2d](../tests/fixtures/strut_parity/elem_elastic_timoshenko_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | Linear, DisplacementControl, LoadControl, Plain, -geomNonlinear |
| 319 | [strut_parity_elem_elastic_timoshenko_3d](../tests/fixtures/strut_parity/elem_elastic_timoshenko_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement | Linear, DisplacementControl, LoadControl, Plain, -geomNonlinear |
| 320 | [strut_parity_elem_elastic_timoshenko_consistent_mass](../tests/fixtures/strut_parity/elem_elastic_timoshenko_consistent_mass.tcl) | 3D, Transient, Step | element_force, node_acceleration, node_displacement | Linear, Newmark, UniformExcitation, -cMass, -mass |
| 321 | [strut_parity_elem_elastic_timoshenko_mass_2d](../tests/fixtures/strut_parity/elem_elastic_timoshenko_mass_2d.tcl) | 2D, Transient, Step | element_force, element_local_force, node_acceleration, node_displacement | PDelta, Newmark, UniformExcitation, -cMass, -mass |
| 322 | [strut_parity_elem_elastomeric_bouc_wen_2d](../tests/fixtures/strut_parity/elem_elastomeric_bouc_wen_2d.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -Mz, -P, -dir, -iter, -mat, -orient, -shearDist |
| 323 | [strut_parity_elem_elastomeric_bouc_wen_3d](../tests/fixtures/strut_parity/elem_elastomeric_bouc_wen_3d.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -My, -Mz, -P, -T, -dir, -iter, -mat, -orient, -shearDist |
| 324 | [strut_parity_elem_elastomeric_plasticity_2d](../tests/fixtures/strut_parity/elem_elastomeric_plasticity_2d.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -Mz, -P, -dir, -mat, -orient, -shearDist |
| 325 | [strut_parity_elem_elastomeric_plasticity_3d](../tests/fixtures/strut_parity/elem_elastomeric_plasticity_3d.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -My, -Mz, -P, -T, -dir, -mat, -orient, -shearDist |
| 326 | [strut_parity_elem_elastomeric_x_cyclic](../tests/fixtures/strut_parity/elem_elastomeric_x_cyclic.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -dir, -mat |
| 327 | [strut_parity_elem_elastomeric_x_uniform](../tests/fixtures/strut_parity/elem_elastomeric_x_uniform.tcl) | 3D, Static, Transient, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement, node_velocity | LoadControl, Newmark, Plain, UniformExcitation, -dir, -mat |
| 328 | [strut_parity_elem_flat_slider_2d_uniform](../tests/fixtures/strut_parity/elem_flat_slider_2d_uniform.tcl) | 2D, Static, Transient, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement, node_velocity | LoadControl, Newmark, Plain, UniformExcitation, -Mz, -P, -dir, -doRayleigh, -mass, -mat, -shearDist |
| 329 | [strut_parity_elem_flat_slider_3d](../tests/fixtures/strut_parity/elem_flat_slider_3d.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -My, -Mz, -P, -T, -dir, -iter, -mat, -orient, -shearDist |
| 330 | [strut_parity_elem_force_beam_cbdi](../tests/fixtures/strut_parity/elem_force_beam_cbdi.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | Corotational, DisplacementControl, LoadControl, Plain, -iter |
| 331 | [strut_parity_elem_force_beam_column2d_steel01_cycle](../tests/fixtures/strut_parity_geo/force_beam_column2d_steel01_cycle.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain |
| 332 | [strut_parity_elem_force_beam_column3d_steel01_cycle](../tests/fixtures/strut_parity_geo/force_beam_column3d_steel01_cycle.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain, -GJ |
| 333 | [strut_parity_elem_four_node_tetrahedron_cyclic](../tests/fixtures/strut_parity/elem_four_node_tetrahedron_cyclic.tcl) | 3D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction, quad_strain, quad_stress | DisplacementControl, LoadControl, Newmark, Plain |
| 334 | [strut_parity_elem_hdr_cyclic](../tests/fixtures/strut_parity/elem_hdr_cyclic.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -dir, -mat |
| 335 | [strut_parity_elem_hdr_uniform](../tests/fixtures/strut_parity/elem_hdr_uniform.tcl) | 3D, Static, Transient, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement, node_velocity | LoadControl, Newmark, Plain, UniformExcitation, -dir, -mat |
| 336 | [strut_parity_elem_joint2d_hysteretic_energy](../tests/fixtures/strut_parity/elem_joint2d_hysteretic_energy.tcl) | 2D, Static, Step | continuum_response, node_displacement | LoadControl, Plain, -damage |
| 337 | [strut_parity_elem_joint2d_large_displacement_1](../tests/fixtures/strut_parity/elem_joint2d_large_displacement_1.tcl) | 2D, Static, Step | continuum_response, node_displacement | LoadControl, Plain, -damage |
| 338 | [strut_parity_elem_joint2d_large_displacement_2](../tests/fixtures/strut_parity/elem_joint2d_large_displacement_2.tcl) | 2D, Static, Step | continuum_response, node_displacement | LoadControl, Plain, -damage |
| 339 | [strut_parity_elem_joint2d_mehanny](../tests/fixtures/strut_parity/elem_joint2d_mehanny.tcl) | 2D, Static, Step | continuum_response, node_displacement | LoadControl, Plain, -damage |
| 340 | [strut_parity_elem_joint2d_panel](../tests/fixtures/strut_parity/elem_joint2d_panel.tcl) | 2D, Static, Step | node_displacement | LoadControl, Plain |
| 341 | [strut_parity_elem_joint2d_park_ang](../tests/fixtures/strut_parity/elem_joint2d_park_ang.tcl) | 2D, Static, Step | continuum_response, node_displacement | LoadControl, Plain, -damage |
| 342 | [strut_parity_elem_joint2d_recorders](../tests/fixtures/strut_parity/elem_joint2d_recorders.tcl) | 2D, Static, Step | continuum_response, node_displacement | LoadControl, Plain, -damage |
| 343 | [strut_parity_elem_joint2d_short_damage](../tests/fixtures/strut_parity/elem_joint2d_short_damage.tcl) | 2D, Static, Step | continuum_response, node_displacement | LoadControl, Plain, -damage |
| 344 | [strut_parity_elem_joint2d_springs](../tests/fixtures/strut_parity/elem_joint2d_springs.tcl) | 2D, Static, Step | node_displacement | LoadControl, Plain |
| 345 | [strut_parity_elem_lead_rubber_x_cyclic](../tests/fixtures/strut_parity/elem_lead_rubber_x_cyclic.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -dir, -mat |
| 346 | [strut_parity_elem_lead_rubber_x_uniform](../tests/fixtures/strut_parity/elem_lead_rubber_x_uniform.tcl) | 3D, Static, Transient, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement, node_velocity | LoadControl, Newmark, Plain, UniformExcitation, -dir, -mat |
| 347 | [strut_parity_elem_mixed_beam_column_2d](../tests/fixtures/strut_parity/elem_mixed_beam_column_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain |
| 348 | [strut_parity_elem_mixed_beam_column_3d](../tests/fixtures/strut_parity/elem_mixed_beam_column_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain |
| 349 | [strut_parity_elem_mixed_beam_column_composite_simpson](../tests/fixtures/strut_parity/elem_mixed_beam_column_composite_simpson.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, CompositeSimpson, DisplacementControl, LoadControl, Plain |
| 350 | [strut_parity_elem_mixed_beam_column_concentrated_curvature](../tests/fixtures/strut_parity/elem_mixed_beam_column_concentrated_curvature.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, ConcentratedCurvature, DisplacementControl, LoadControl, Plain |
| 351 | [strut_parity_elem_mixed_beam_column_concentrated_plasticity](../tests/fixtures/strut_parity/elem_mixed_beam_column_concentrated_plasticity.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, ConcentratedPlasticity, DisplacementControl, LoadControl, Plain |
| 352 | [strut_parity_elem_mixed_beam_column_fiber_2d](../tests/fixtures/strut_parity/elem_mixed_beam_column_fiber_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain |
| 353 | [strut_parity_elem_mixed_beam_column_fiber_3d](../tests/fixtures/strut_parity/elem_mixed_beam_column_fiber_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain, -GJ |
| 354 | [strut_parity_elem_mixed_beam_column_fiber_geom_2d](../tests/fixtures/strut_parity/elem_mixed_beam_column_fiber_geom_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain, -geomNonlinear |
| 355 | [strut_parity_elem_mixed_beam_column_fiber_geom_3d](../tests/fixtures/strut_parity/elem_mixed_beam_column_fiber_geom_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain, -geomNonlinear, -GJ |
| 356 | [strut_parity_elem_mixed_beam_column_fixed_location](../tests/fixtures/strut_parity/elem_mixed_beam_column_fixed_location.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, FixedLocation, DisplacementControl, LoadControl, Plain |
| 357 | [strut_parity_elem_mixed_beam_column_geom_2d](../tests/fixtures/strut_parity/elem_mixed_beam_column_geom_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain, -geomNonlinear |
| 358 | [strut_parity_elem_mixed_beam_column_geom_3d](../tests/fixtures/strut_parity/elem_mixed_beam_column_geom_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain, -geomNonlinear |
| 359 | [strut_parity_elem_mixed_beam_column_hinge_endpoint](../tests/fixtures/strut_parity/elem_mixed_beam_column_hinge_endpoint.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, HingeEndpoint, DisplacementControl, LoadControl, Plain |
| 360 | [strut_parity_elem_mixed_beam_column_hinge_geometry_2d](../tests/fixtures/strut_parity/elem_mixed_beam_column_hinge_geometry_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | Corotational, HingeRadauTwo, DisplacementControl, LoadControl, Plain, -geomNonlinear |
| 361 | [strut_parity_elem_mixed_beam_column_hinge_midpoint](../tests/fixtures/strut_parity/elem_mixed_beam_column_hinge_midpoint.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, HingeMidpoint, DisplacementControl, LoadControl, Plain |
| 362 | [strut_parity_elem_mixed_beam_column_hinge_radau](../tests/fixtures/strut_parity/elem_mixed_beam_column_hinge_radau.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, HingeRadau, DisplacementControl, LoadControl, Plain |
| 363 | [strut_parity_elem_mixed_beam_column_hinge_radau_two](../tests/fixtures/strut_parity/elem_mixed_beam_column_hinge_radau_two.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, HingeRadauTwo, DisplacementControl, LoadControl, Plain |
| 364 | [strut_parity_elem_mixed_beam_column_low_order](../tests/fixtures/strut_parity/elem_mixed_beam_column_low_order.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, LowOrder, DisplacementControl, LoadControl, Plain |
| 365 | [strut_parity_elem_mixed_beam_column_mid_distance](../tests/fixtures/strut_parity/elem_mixed_beam_column_mid_distance.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, MidDistance, DisplacementControl, LoadControl, Plain |
| 366 | [strut_parity_elem_mixed_beam_column_newton_cotes](../tests/fixtures/strut_parity/elem_mixed_beam_column_newton_cotes.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, NewtoCotes, DisplacementControl, LoadControl, Plain |
| 367 | [strut_parity_elem_mixed_beam_column_no_rayleigh_2d](../tests/fixtures/strut_parity/elem_mixed_beam_column_no_rayleigh_2d.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement | Linear, Lobatto, Newmark, UniformExcitation, -doRayleigh, -mass |
| 368 | [strut_parity_elem_mixed_beam_column_no_rayleigh_3d](../tests/fixtures/strut_parity/elem_mixed_beam_column_no_rayleigh_3d.tcl) | 3D, Transient, Step | element_force, node_acceleration, node_displacement | Linear, Lobatto, Newmark, UniformExcitation, -doRayleigh, -mass |
| 369 | [strut_parity_elem_mixed_beam_column_nonuniform_2d](../tests/fixtures/strut_parity/elem_mixed_beam_column_nonuniform_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain |
| 370 | [strut_parity_elem_mixed_beam_column_nonuniform_3d](../tests/fixtures/strut_parity/elem_mixed_beam_column_nonuniform_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Lobatto, DisplacementControl, LoadControl, Plain, -GJ |
| 371 | [strut_parity_elem_mixed_beam_column_trapezoidal](../tests/fixtures/strut_parity/elem_mixed_beam_column_trapezoidal.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, Trapezoidal, DisplacementControl, LoadControl, Plain |
| 372 | [strut_parity_elem_mixed_beam_column_user_defined](../tests/fixtures/strut_parity/elem_mixed_beam_column_user_defined.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, UserDefined, DisplacementControl, LoadControl, Plain |
| 373 | [strut_parity_elem_mixed_beam_column_user_hinge](../tests/fixtures/strut_parity/elem_mixed_beam_column_user_hinge.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement, section_deformation, section_force | PDelta, UserHinge, DisplacementControl, LoadControl, Plain |
| 374 | [strut_parity_elem_multi_fp_2d_cyclic](../tests/fixtures/strut_parity/elem_multi_fp_2d_cyclic.tcl) | 2D, Static, Step | element_force, node_displacement | LoadControl, Plain, -material, -triple |
| 375 | [strut_parity_elem_mvlem_3d_cyclic](../tests/fixtures/strut_parity/elem_mvlem_3d_cyclic.tcl) | 3D, Static, Transient, Reversing displacement, Step | element_force, mvlem_wall_response, node_displacement, node_reaction | DisplacementControl, LoadControl, Newmark, Plain, UniformExcitation, -CoR, -Density, -Poisson, -ThickMod, -matConcrete, -matShear, -matSteel, -rho, -thick, -width, -GapClose |
| 376 | [strut_parity_elem_mvlem_cyclic](../tests/fixtures/strut_parity/elem_mvlem_cyclic.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction | DisplacementControl, LoadControl, Plain, -matConcrete, -matShear, -matSteel, -rho, -thick, -width, -GapClose |
| 377 | [strut_parity_elem_pile_toe_3d](../tests/fixtures/strut_parity/elem_pile_toe_3d.tcl) | 3D, Static, Step | element_force, node_displacement | Linear, LoadControl, Plain |
| 378 | [strut_parity_elem_pile_toe_3d_transient](../tests/fixtures/strut_parity/elem_pile_toe_3d_transient.tcl) | 3D, Transient, Step | element_force, node_displacement | Linear, Newmark, Plain |
| 379 | [strut_parity_elem_rj_watson_2d](../tests/fixtures/strut_parity/elem_rj_watson_2d.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -Mz, -P, -Vy, -dir, -iter, -kFactUplift, -mat, -orient, -shearDist |
| 380 | [strut_parity_elem_rj_watson_3d](../tests/fixtures/strut_parity/elem_rj_watson_3d.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -My, -Mz, -P, -T, -Vy, -Vz, -dir, -iter, -kFactUplift, -mat, -orient, -shearDist |
| 381 | [strut_parity_elem_sfi_mvlem_3d_cracking](../tests/fixtures/strut_parity/elem_sfi_mvlem_3d_cracking.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, sfi_wall_response | DisplacementControl, Plain, -CoR, -Eave, -Poisson, -ThickMod, -mat, -thick, -width, -GapClose |
| 382 | [strut_parity_elem_sfi_mvlem_3d_cyclic](../tests/fixtures/strut_parity/elem_sfi_mvlem_3d_cyclic.tcl) | 3D, Static, Transient, Reversing displacement, Step | element_force, node_displacement, node_reaction, sfi_wall_response | DisplacementControl, LoadControl, Newmark, Plain, -CoR, -Density, -Poisson, -ThickMod, -mat, -thick, -width, -GapClose |
| 383 | [strut_parity_elem_sfi_mvlem_3d_high_drift](../tests/fixtures/strut_parity/elem_sfi_mvlem_3d_high_drift.tcl) | 3D, Static, Transient, Reversing displacement, Step | element_force, node_displacement, node_reaction, sfi_wall_response | DisplacementControl, LoadControl, Newmark, Plain, -CoR, -Density, -Poisson, -ThickMod, -mat, -thick, -width, -GapClose |
| 384 | [strut_parity_elem_shell_asdshellq4_corot](../tests/fixtures/strut_parity/elem_shell_asdshellq4_corot.tcl) | 3D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain, -corotational |
| 385 | [strut_parity_elem_shell_asdshellq4_corot_beta_k_comm](../tests/fixtures/strut_parity/elem_shell_asdshellq4_corot.tcl) | 3D, Static, Transient, Disabled, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain, -corotational |
| 386 | [strut_parity_elem_shell_asdshellq4_corot_beta_k_init](../tests/fixtures/strut_parity/elem_shell_asdshellq4_corot.tcl) | 3D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain, -corotational |
| 387 | [strut_parity_elem_shell_asdshellt3_corot](../tests/fixtures/strut_parity/elem_shell_asdshellt3_corot.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Plain, -corotational, -local |
| 388 | [strut_parity_elem_shell_asdshellt3_reduced](../tests/fixtures/strut_parity/elem_shell_asdshellt3_reduced.tcl) | 3D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain, -drillingNL, -reducedIntegration |
| 389 | [strut_parity_elem_shell_asdshellt3_secstif](../tests/fixtures/strut_parity/elem_shell_asdshellt3_secstif.tcl) | 3D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain, -damp, -drillingNL, -reducedIntegration |
| 390 | [strut_parity_elem_shell_dkgt_nonlinear](../tests/fixtures/strut_parity/elem_shell_dkgt_nonlinear.tcl) | 3D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain |
| 391 | [strut_parity_elem_shell_mitc9_nonlinear](../tests/fixtures/strut_parity/elem_shell_mitc9_nonlinear.tcl) | 3D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain |
| 392 | [strut_parity_elem_shell_nldkgq_nonlinear](../tests/fixtures/strut_parity/elem_shell_nldkgq_nonlinear.tcl) | 3D, Static, Transient, Disabled, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain |
| 393 | [strut_parity_elem_shell_nldkgt_nonlinear](../tests/fixtures/strut_parity/elem_shell_nldkgt_nonlinear.tcl) | 3D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, Newmark, Plain |
| 394 | [strut_parity_elem_single_fp_2d](../tests/fixtures/strut_parity/elem_single_fp_2d.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -Mz, -P, -dir, -inclVertDisp, -iter, -mat, -orient |
| 395 | [strut_parity_elem_single_fp_3d](../tests/fixtures/strut_parity/elem_single_fp_3d.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | DisplacementControl, LoadControl, Plain, -My, -Mz, -P, -T, -dir, -inclVertDisp, -iter, -kFactUplift, -mat, -orient, -shearDist |
| 396 | [strut_parity_elem_ten_node_tetrahedron_cyclic](../tests/fixtures/strut_parity/elem_ten_node_tetrahedron_cyclic.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, node_reaction, quad_strain, quad_stress | DisplacementControl, Plain |
| 397 | [strut_parity_elem_tri6n_cyclic](../tests/fixtures/strut_parity/elem_tri6n_cyclic.tcl) | 2D, Static, Transient, Reversing displacement, Step | node_displacement, node_reaction, quad_strain, quad_stress | DisplacementControl, LoadControl, Newmark, Plain |
| 398 | [strut_parity_elem_triple_friction_pendulum_cyclic](../tests/fixtures/strut_parity/elem_triple_friction_pendulum_cyclic.tcl) | 3D, Static, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement | LoadControl, Plain, -dir, -mat |
| 399 | [strut_parity_elem_triple_friction_pendulum_uniform](../tests/fixtures/strut_parity/elem_triple_friction_pendulum_uniform.tcl) | 3D, Static, Transient, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement, node_velocity | LoadControl, Newmark, Plain, UniformExcitation, -dir, -mat |
| 400 | [strut_parity_elem_twonodelink_cyclic](../tests/fixtures/strut_parity/elem_twonodelink_cyclic.tcl) | 3D, Static, Reversing displacement, Step | element_basic_force, element_deformation, element_force, element_local_force, node_displacement, node_reaction | DisplacementControl, LoadControl, Plain, -dir, -mat, -orient, -pDelta, -shearDist |
| 401 | [strut_parity_elem_zero_length_contact_2d](../tests/fixtures/strut_parity/elem_zero_length_contact_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat, -normal |
| 402 | [strut_parity_elem_zero_length_contact_3d_plane](../tests/fixtures/strut_parity/elem_zero_length_contact_3d_plane.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 403 | [strut_parity_elem_zero_length_contact_3d_radial](../tests/fixtures/strut_parity/elem_zero_length_contact_3d_radial.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 404 | [strut_parity_elem_zero_length_contact_asdimplex_implex](../tests/fixtures/strut_parity/elem_zero_length_contact_asdimplex_implex.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement | DisplacementControl, Plain, -dir, -intType, -mat, -orient |
| 405 | [strut_parity_elem_zero_length_contact_asdimplex_implicit](../tests/fixtures/strut_parity/elem_zero_length_contact_asdimplex_implicit.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat, -orient |
| 406 | [strut_parity_elem_zero_length_contact_asdimplex_mixed](../tests/fixtures/strut_parity/elem_zero_length_contact_asdimplex_mixed.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement | DisplacementControl, Plain, -dir, -mat, -orient |
| 407 | [strut_parity_elem_zero_length_contact_asdimplex_spatial](../tests/fixtures/strut_parity/elem_zero_length_contact_asdimplex_spatial.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat, -orient |
| 408 | [strut_parity_elem_zero_length_contact_asdimplex_transient](../tests/fixtures/strut_parity/elem_zero_length_contact_asdimplex_transient.tcl) | 2D, Static, Transient, Step | element_force, element_local_force, node_displacement | DisplacementControl, Newmark, Plain, -dir, -doRayleigh, -intType, -mat, -orient |
| 409 | [strut_parity_elem_zero_length_contact_nts2d_long](../tests/fixtures/strut_parity/elem_zero_length_contact_nts2d_long.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement | DisplacementControl, Plain, -Nodes, -dir, -mat, -pNdNum, -sNdNum |
| 410 | [strut_parity_elem_zero_length_contact_nts2d_short](../tests/fixtures/strut_parity/elem_zero_length_contact_nts2d_short.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -Nodes, -dir, -mat, -pNdNum, -sNdNum |
| 411 | [strut_parity_elem_zero_length_interface_2d_mixed](../tests/fixtures/strut_parity/elem_zero_length_interface_2d_mixed.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -Nodes, -dir, -dof, -mat, -pNdNum, -sNdNum |
| 412 | [strut_parity_elem_zero_length_interface_2d_two_sided](../tests/fixtures/strut_parity/elem_zero_length_interface_2d_two_sided.tcl) | 2D, Static, Reversing displacement, Step | element_force, element_local_force, node_displacement | DisplacementControl, Plain, -Nodes, -dir, -dof, -mat, -pNdNum, -sNdNum |
| 413 | [strut_parity_elem_zero_length_nd_2d](../tests/fixtures/strut_parity/elem_zero_length_nd_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -orient |
| 414 | [strut_parity_elem_zero_length_nd_3d](../tests/fixtures/strut_parity/elem_zero_length_nd_3d.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -orient |
| 415 | [strut_parity_elem_zero_length_nd_material_2d](../tests/fixtures/strut_parity/elem_zero_length_nd_material_2d.tcl) | 2D, Static, Reversing displacement, Step | continuum_response, element_force, node_displacement | DisplacementControl, Plain, -orient |
| 416 | [strut_parity_elem_zero_length_nd_material_3d](../tests/fixtures/strut_parity/elem_zero_length_nd_material_3d.tcl) | 3D, Static, Reversing displacement, Step | continuum_response, element_force, node_displacement | DisplacementControl, Plain, -orient |
| 417 | [strut_parity_elem_zero_length_nd_material_pimy](../tests/fixtures/strut_parity/elem_zero_length_nd_material_pimy.tcl) | 3D, Static, Reversing displacement, Step | continuum_response, element_force, node_displacement | DisplacementControl, Plain, -orient |
| 418 | [strut_parity_elem_zero_length_nd_rayleigh](../tests/fixtures/strut_parity/elem_zero_length_nd_rayleigh.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement | Newmark, UniformExcitation, -orient |
| 419 | [strut_parity_elem_zerolength_section_3d](../tests/fixtures/strut_parity/elem_zerolength_section_3d.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, LoadControl, Plain, -section |
| 420 | [strut_parity_geo_asd_boundary_2d_free_field_cyclic](../tests/fixtures/strut_parity_geo/asd_boundary_2d_free_field_cyclic.tcl) | 2D, Static, Transient, Step | element_force, node_displacement, node_velocity, quad_strain, quad_stress | LoadControl, Newmark, Plain, -fx |
| 421 | [strut_parity_geo_asd_boundary_2d_pimy_cyclic](../tests/fixtures/strut_parity_geo/asd_boundary_2d_pimy_cyclic.tcl) | 2D, Static, Transient, Step | element_force, node_displacement, node_velocity, quad_strain, quad_stress | LoadControl, Newmark, Plain, -fx |
| 422 | [strut_parity_geo_asd_boundary_3d_corner_cyclic](../tests/fixtures/strut_parity_geo/asd_boundary_3d_corner_cyclic.tcl) | 3D, Static, Transient, Step | asd_response, element_force, node_displacement, node_velocity, quad_state, quad_stress | LoadControl, Newmark, Plain, -fx, -fz |
| 423 | [strut_parity_geo_asd_boundary_3d_drucker_prager_cyclic](../tests/fixtures/strut_parity_geo/asd_boundary_3d_drucker_prager_cyclic.tcl) | 3D, Static, Transient, Step | asd_response, element_force, node_displacement, node_velocity, quad_state, quad_stress | LoadControl, Newmark, Plain, -fx, -fz |
| 424 | [strut_parity_geo_asd_concrete_3d_brick](../tests/fixtures/strut_parity_geo/asd_concrete_3d_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_state, quad_strain, quad_stress | DisplacementControl, Plain, -Kc, -autoRegularization, -cdf, -crackPlanes, -fc |
| 425 | [strut_parity_geo_asd_concrete_3d_implex](../tests/fixtures/strut_parity_geo/asd_concrete_3d_implex.tcl) | 3D, Transient, Step | node_displacement, quad_state, quad_strain, quad_stress | Newmark, Plain, -crackPlanes, -eta, -fc, -ft, -implex, -implexAlpha, -implexControl |
| 426 | [strut_parity_geo_asd_concrete_3d_shell](../tests/fixtures/strut_parity_geo/asd_concrete_3d_shell.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain, -Cd, -Ce, -Cs, -Td, -Te, -Ts, -cdf, -tangent |
| 427 | [strut_parity_geo_bbarbrickup_drucker_prager_cyclic](../tests/fixtures/strut_parity_geo/bbarbrickup_drucker_prager_cyclic.tcl) | 3D, Transient, Step | node_displacement, node_velocity, quad_state, quad_strain, quad_stress | Newmark, Plain |
| 428 | [strut_parity_geo_bbarbrickup_lumped_cyclic](../tests/fixtures/strut_parity_geo/bbarbrickup_lumped_cyclic.tcl) | 3D, Transient, Step | node_displacement, node_velocity, quad_state, quad_strain, quad_stress | Newmark, Plain, -lumped |
| 429 | [strut_parity_geo_bbarquadup_elastic_cyclic](../tests/fixtures/strut_parity_geo/bbarquadup_elastic_cyclic.tcl) | 2D, Transient, Step | node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain |
| 430 | [strut_parity_geo_bbarquadup_pimy_cyclic](../tests/fixtures/strut_parity_geo/bbarquadup_pimy_cyclic.tcl) | 2D, Transient, Step | node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain |
| 431 | [strut_parity_geo_beam_contact2d_slide](../tests/fixtures/strut_parity_geo/beam_contact2d_slide.tcl) | 2D, Static, Step | contact_friction_force, contact_primary_force, contact_scalar_force, contact_secondary_force, node_displacement | Linear, LoadControl, Plain, -dir, -mat |
| 432 | [strut_parity_geo_beam_contact2d_slide_displacement](../tests/fixtures/strut_parity_geo/beam_contact2d_slide_displacement.tcl) | 2D, Static, Reversing displacement, Step | contact_friction_force, contact_primary_force, contact_scalar_force, contact_secondary_force, node_displacement | Linear, DisplacementControl, LoadControl, Plain, -dir, -mat |
| 433 | [strut_parity_geo_bounding_cam_clay_quad](../tests/fixtures/strut_parity_geo/bounding_cam_clay_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_state, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 434 | [strut_parity_geo_brick20up_pimy_cyclic](../tests/fixtures/strut_parity_geo/brick20up_pimy_cyclic.tcl) | 3D, Transient, Step | node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain |
| 435 | [strut_parity_geo_brickup_drucker_prager_cyclic](../tests/fixtures/strut_parity_geo/brickup_drucker_prager_cyclic.tcl) | 3D, Transient, Step | node_displacement, node_velocity, quad_state, quad_strain, quad_stress | Newmark, Plain |
| 436 | [strut_parity_geo_brickup_lumped_cyclic](../tests/fixtures/strut_parity_geo/brickup_lumped_cyclic.tcl) | 3D, Transient, Step | node_displacement, node_velocity, quad_state, quad_strain, quad_stress | Newmark, Plain, -lumped |
| 437 | [strut_parity_geo_concretes_single_panel](../tests/fixtures/strut_parity_geo/concretes_single_panel.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, node_reaction | DisplacementControl, LoadControl, Plain |
| 438 | [strut_parity_geo_cyc_liq_cp_axial_load](../tests/fixtures/strut_parity_geo/cyc_liq_cp_axial_load.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 439 | [strut_parity_geo_cyc_liq_cp_brick](../tests/fixtures/strut_parity_geo/cyc_liq_cp_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 440 | [strut_parity_geo_cyc_liq_cpsp_brick](../tests/fixtures/strut_parity_geo/cyc_liq_cpsp_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 441 | [strut_parity_geo_cyc_liq_cpsp_quadup](../tests/fixtures/strut_parity_geo/cyc_liq_cpsp_quadup.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 442 | [strut_parity_geo_drucker_prager_kinematic_state](../tests/fixtures/strut_parity_geo/drucker_prager_kinematic_state.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_state, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 443 | [strut_parity_geo_drucker_prager_single_brick](../tests/fixtures/strut_parity_geo/drucker_prager_single_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 444 | [strut_parity_geo_elastic_orthotropic_brick](../tests/fixtures/strut_parity_geo/elastic_orthotropic_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 445 | [strut_parity_geo_elastic_orthotropic_shell](../tests/fixtures/strut_parity_geo/elastic_orthotropic_shell.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 446 | [strut_parity_geo_elliptical_section](../tests/fixtures/strut_parity_geo/elliptical_section.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, section_deformation, section_force | DisplacementControl, LoadControl, Plain, -orient |
| 447 | [strut_parity_geo_fluid_solid_porous_quad9up](../tests/fixtures/strut_parity_geo/fluid_solid_porous_quad9up.tcl) | 2D, Static, Step | node_displacement, quad_pressure, quad_strain, quad_stress | LoadControl, Plain |
| 448 | [strut_parity_geo_fluid_solid_porous_quadup](../tests/fixtures/strut_parity_geo/fluid_solid_porous_quadup.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_pressure, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 449 | [strut_parity_geo_fluid_solid_porous_sspbrickup](../tests/fixtures/strut_parity_geo/fluid_solid_porous_sspbrickup.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_pressure, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 450 | [strut_parity_geo_fsam_single_panel](../tests/fixtures/strut_parity_geo/fsam_single_panel.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, LoadControl, Plain, -mat, -thick, -width, -GapClose |
| 451 | [strut_parity_geo_initial_state_wrapper](../tests/fixtures/strut_parity_geo/initial_state_wrapper.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 452 | [strut_parity_geo_iso2spring_section](../tests/fixtures/strut_parity_geo/iso2spring_section.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, section_deformation, section_force | DisplacementControl, LoadControl, Plain |
| 453 | [strut_parity_geo_j2_cyclic_bounding_surface_quad](../tests/fixtures/strut_parity_geo/j2_cyclic_bounding_surface_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 454 | [strut_parity_geo_j2_cyclic_bounding_surface_viscous](../tests/fixtures/strut_parity_geo/j2_cyclic_bounding_surface_viscous.tcl) | 2D, Transient, Step | node_displacement, quad_strain, quad_stress | Newmark, Plain |
| 455 | [strut_parity_geo_j2_plasticity_brick](../tests/fixtures/strut_parity_geo/j2_plasticity_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 456 | [strut_parity_geo_j2_plasticity_plate_fiber](../tests/fixtures/strut_parity_geo/j2_plasticity_plate_fiber.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 457 | [strut_parity_geo_j2_plasticity_shell](../tests/fixtures/strut_parity_geo/j2_plasticity_shell.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 458 | [strut_parity_geo_j2_plasticity_sspquad](../tests/fixtures/strut_parity_geo/j2_plasticity_sspquad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_stress | DisplacementControl, Plain |
| 459 | [strut_parity_geo_j2_plasticity_viscous_brick](../tests/fixtures/strut_parity_geo/j2_plasticity_viscous_brick.tcl) | 3D, Transient, Step | node_displacement, quad_strain, quad_stress | Newmark, Plain |
| 460 | [strut_parity_geo_j2_plasticity_viscous_plate_fiber](../tests/fixtures/strut_parity_geo/j2_plasticity_viscous_plate_fiber.tcl) | 3D, Transient, Step | node_displacement, quad_strain, quad_stress | Newmark, Plain |
| 461 | [strut_parity_geo_layered_shell_wall_cyclic](../tests/fixtures/strut_parity_geo/layered_shell_wall_cyclic.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, quad_stress | DisplacementControl, LoadControl, Plain |
| 462 | [strut_parity_geo_liq_spring_effective_stress_series](../tests/fixtures/strut_parity_geo/liq_spring_effective_stress_series.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat, -timeSeries |
| 463 | [strut_parity_geo_liq_springs_porous](../tests/fixtures/strut_parity_geo/liq_springs_porous.tcl) | 2D, Transient, Step | element_force, node_displacement | Newmark, Plain, -dir, -mat |
| 464 | [strut_parity_geo_liq_springs_quad_up](../tests/fixtures/strut_parity_geo/liq_springs_quad_up.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 465 | [strut_parity_geo_liq_springs_sspquadup](../tests/fixtures/strut_parity_geo/liq_springs_sspquadup.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 466 | [strut_parity_geo_liq_springs_sspquadup_wrapper](../tests/fixtures/strut_parity_geo/liq_springs_sspquadup_wrapper.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity, quad_stress | Newmark, Plain, -dir, -mat |
| 467 | [strut_parity_geo_liq_springs_sspquadup_wrapper_higher_order](../tests/fixtures/strut_parity_geo/liq_springs_sspquadup_wrapper_higher_order.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity, quad_stress | Newmark, Plain, -dir, -mat |
| 468 | [strut_parity_geo_liq_springs_sspquadup_wrapper_pdmy](../tests/fixtures/strut_parity_geo/liq_springs_sspquadup_wrapper_pdmy.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity, quad_stress | Newmark, Plain, -dir, -mat |
| 469 | [strut_parity_geo_liq_springs_sspquadup_wrapper_restart](../tests/fixtures/strut_parity_geo/liq_springs_sspquadup_wrapper_restart.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity, quad_stress | Newmark, Plain, -dir, -mat |
| 470 | [strut_parity_geo_lysmertriangle_drucker_prager_cyclic](../tests/fixtures/strut_parity_geo/lysmertriangle_drucker_prager_cyclic.tcl) | 3D, Transient, Step | element_force, node_displacement, node_velocity, quad_state, quad_stress | Newmark, Plain |
| 471 | [strut_parity_geo_manzari_single_brick](../tests/fixtures/strut_parity_geo/manzari_single_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 472 | [strut_parity_geo_manzari_single_implicit](../tests/fixtures/strut_parity_geo/manzari_single_implicit.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 473 | [strut_parity_geo_manzari_single_quad](../tests/fixtures/strut_parity_geo/manzari_single_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 474 | [strut_parity_geo_manzari_single_sspbrickup](../tests/fixtures/strut_parity_geo/manzari_single_sspbrickup.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 475 | [strut_parity_geo_multi_yield_surface_clay_quad](../tests/fixtures/strut_parity_geo/multi_yield_surface_clay_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 476 | [strut_parity_geo_mvlem_cyclic](../tests/fixtures/strut_parity_geo/mvlem_cyclic.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction | DisplacementControl, LoadControl, Plain, -matConcrete, -matShear, -matSteel, -rho, -thick, -width, -GapClose |
| 477 | [strut_parity_geo_nd_fiber_2d_disp](../tests/fixtures/strut_parity_geo/nd_fiber_2d_disp.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain |
| 478 | [strut_parity_geo_nd_fiber_2d_force](../tests/fixtures/strut_parity_geo/nd_fiber_2d_force.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain |
| 479 | [strut_parity_geo_nd_fiber_3d_disp](../tests/fixtures/strut_parity_geo/nd_fiber_3d_disp.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain, -GJ |
| 480 | [strut_parity_geo_nd_fiber_3d_force](../tests/fixtures/strut_parity_geo/nd_fiber_3d_force.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain, -GJ |
| 481 | [strut_parity_geo_pdmy02_column_plastic_gravity](../tests/fixtures/strut_parity_geo/pdmy02_column_plastic_gravity.tcl) | 2D, Transient, Step | node_displacement, node_velocity, quad_strain, quad_stress | Newmark |
| 482 | [strut_parity_geo_pdmy02_column_plastic_gravity_loose](../tests/fixtures/strut_parity_geo/pdmy02_column_plastic_gravity_loose.tcl) | 2D, Transient, Disabled, Step | node_displacement, node_velocity, quad_strain, quad_stress | Newmark |
| 483 | [strut_parity_geo_pdmy02_direct_shear_brick](../tests/fixtures/strut_parity_geo/pdmy02_direct_shear_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 484 | [strut_parity_geo_pdmy02_direct_shear_sspquad](../tests/fixtures/strut_parity_geo/pdmy02_direct_shear_sspquad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 485 | [strut_parity_geo_pdmy02_plastic_hold_bifurcation](../tests/fixtures/strut_parity_geo/pdmy02_plastic_hold_bifurcation.tcl) | 3D, Static, Disabled, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 486 | [strut_parity_geo_pdmy02_single_brick](../tests/fixtures/strut_parity_geo/pdmy02_single_brick.tcl) | 3D, Static, Disabled, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 487 | [strut_parity_geo_pdmy02_single_quad](../tests/fixtures/strut_parity_geo/pdmy02_single_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 488 | [strut_parity_geo_pdmy02_single_sspbrickup](../tests/fixtures/strut_parity_geo/pdmy02_single_sspbrickup.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 489 | [strut_parity_geo_pdmy02_single_sspquad](../tests/fixtures/strut_parity_geo/pdmy02_single_sspquad.tcl) | 2D, Static, Disabled, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 490 | [strut_parity_geo_pdmy03_single_brick](../tests/fixtures/strut_parity_geo/pdmy03_single_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 491 | [strut_parity_geo_pdmy03_single_curve](../tests/fixtures/strut_parity_geo/pdmy03_single_curve.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 492 | [strut_parity_geo_pdmy03_single_quad](../tests/fixtures/strut_parity_geo/pdmy03_single_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 493 | [strut_parity_geo_pdmy_single_quad](../tests/fixtures/strut_parity_geo/pdmy_single_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 494 | [strut_parity_geo_pimy_single_quad](../tests/fixtures/strut_parity_geo/pimy_single_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 495 | [strut_parity_geo_plastic_damage_concrete_brick](../tests/fixtures/strut_parity_geo/plastic_damage_concrete_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, Plain |
| 496 | [strut_parity_geo_plastic_damage_concrete_plane_stress](../tests/fixtures/strut_parity_geo/plastic_damage_concrete_plane_stress.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, Plain |
| 497 | [strut_parity_geo_plastic_damage_concrete_quad](../tests/fixtures/strut_parity_geo/plastic_damage_concrete_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, Plain |
| 498 | [strut_parity_geo_plastic_damage_concrete_shell](../tests/fixtures/strut_parity_geo/plastic_damage_concrete_shell.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 499 | [strut_parity_geo_pm4sand_single_quad](../tests/fixtures/strut_parity_geo/pm4sand_single_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 500 | [strut_parity_geo_pm4sand_single_quad9up](../tests/fixtures/strut_parity_geo/pm4sand_single_quad9up.tcl) | 2D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 501 | [strut_parity_geo_pm4sand_single_quadup](../tests/fixtures/strut_parity_geo/pm4sand_single_quadup.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 502 | [strut_parity_geo_pm4sand_single_sspquad](../tests/fixtures/strut_parity_geo/pm4sand_single_sspquad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 503 | [strut_parity_geo_pm4silt_single_quad](../tests/fixtures/strut_parity_geo/pm4silt_single_quad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 504 | [strut_parity_geo_pm4silt_single_quad9up](../tests/fixtures/strut_parity_geo/pm4silt_single_quad9up.tcl) | 2D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 505 | [strut_parity_geo_pm4silt_single_quadup](../tests/fixtures/strut_parity_geo/pm4silt_single_quadup.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 506 | [strut_parity_geo_pm4silt_single_sspquad](../tests/fixtures/strut_parity_geo/pm4silt_single_sspquad.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 507 | [strut_parity_geo_pml2d_12_pimy_cyclic](../tests/fixtures/strut_parity_geo/pml2d_12_pimy_cyclic.tcl) | 2D, Transient, Step | node_displacement, quad_stress | Newmark, Plain |
| 508 | [strut_parity_geo_pml2d_3_pimy_cyclic](../tests/fixtures/strut_parity_geo/pml2d_3_pimy_cyclic.tcl) | 2D, Transient, Step | node_displacement, quad_stress | Newmark, Plain |
| 509 | [strut_parity_geo_pml2d_5_pimy_cyclic](../tests/fixtures/strut_parity_geo/pml2d_5_pimy_cyclic.tcl) | 2D, Transient, Step | node_displacement, quad_stress | Newmark, Plain |
| 510 | [strut_parity_geo_pml2d_pimy_cyclic](../tests/fixtures/strut_parity_geo/pml2d_pimy_cyclic.tcl) | 2D, Transient, Step | node_displacement, quad_stress | Newmark, Plain |
| 511 | [strut_parity_geo_pml2d_viscous_pimy_cyclic](../tests/fixtures/strut_parity_geo/pml2d_viscous_pimy_cyclic.tcl) | 2D, Transient, Step | node_displacement, quad_stress | Newmark, Plain |
| 512 | [strut_parity_geo_pml3d_drucker_prager_cyclic](../tests/fixtures/strut_parity_geo/pml3d_drucker_prager_cyclic.tcl) | 3D, Transient, Step | node_displacement, quad_state, quad_stress | Newmark, Plain, -alphabeta |
| 513 | [strut_parity_geo_pressure_dependent_elastic_brick](../tests/fixtures/strut_parity_geo/pressure_dependent_elastic_brick.tcl) | 3D, Static, Reversing displacement, Step | node_displacement, quad_strain, quad_stress | DisplacementControl, LoadControl, Plain |
| 514 | [strut_parity_geo_pysimple1_cyclic](../tests/fixtures/strut_parity_geo/pysimple1_cyclic.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 515 | [strut_parity_geo_quad9_4_up_column](../tests/fixtures/strut_parity_geo/quad9_4_up_column.tcl) | 2D, Transient, Step | node_displacement, node_velocity, quad_stress | Newmark, Plain, UniformExcitation |
| 516 | [strut_parity_geo_quadup_column](../tests/fixtures/strut_parity_geo/quadup_column.tcl) | 2D, Transient, Step | node_displacement, node_velocity, quad_stress | Newmark, Plain, UniformExcitation |
| 517 | [strut_parity_geo_quadup_penalty_pore_e8](../tests/fixtures/strut_parity_geo/quadup_penalty_pore_e8.tcl) | 2D, Transient, Step | node_displacement, node_velocity | Newmark |
| 518 | [strut_parity_geo_quadup_penalty_pore_eqdof](../tests/fixtures/strut_parity_geo/quadup_penalty_pore_eqdof.tcl) | 2D, Transient, Disabled, Step | node_displacement, node_velocity | Newmark |
| 519 | [strut_parity_geo_qzsimple1_cyclic](../tests/fixtures/strut_parity_geo/qzsimple1_cyclic.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 520 | [strut_parity_geo_rc_section_2d](../tests/fixtures/strut_parity_geo/rc_section_2d.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain |
| 521 | [strut_parity_geo_sanisand_ms_single_brick](../tests/fixtures/strut_parity_geo/sanisand_ms_single_brick.tcl) | 3D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 522 | [strut_parity_geo_sanisand_ms_single_quad](../tests/fixtures/strut_parity_geo/sanisand_ms_single_quad.tcl) | 2D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 523 | [strut_parity_geo_sanisand_ms_single_sspbrickup](../tests/fixtures/strut_parity_geo/sanisand_ms_single_sspbrickup.tcl) | 3D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 524 | [strut_parity_geo_sfi_mvlem_crack_reaction](../tests/fixtures/strut_parity_geo/sfi_mvlem_crack_reaction.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, sfi_wall_response | DisplacementControl, LoadControl, Plain, -mat, -thick, -width, -GapClose |
| 525 | [strut_parity_geo_sfi_mvlem_cyclic](../tests/fixtures/strut_parity_geo/sfi_mvlem_cyclic.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, sfi_wall_response | DisplacementControl, LoadControl, Plain, -mat, -thick, -width, -GapClose |
| 526 | [strut_parity_geo_sspbrickup_column](../tests/fixtures/strut_parity_geo/sspbrickup_column.tcl) | 3D, Transient, Step | node_displacement, node_velocity, quad_stress | Newmark, Plain, UniformExcitation |
| 527 | [strut_parity_geo_sspquadup_cyclic](../tests/fixtures/strut_parity_geo/sspquadup_cyclic.tcl) | 2D, Transient, Step | node_displacement, node_velocity, quad_strain, quad_stress | Newmark, Plain |
| 528 | [strut_parity_geo_stress_density_single_quad](../tests/fixtures/strut_parity_geo/stress_density_single_quad.tcl) | 2D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 529 | [strut_parity_geo_stress_density_single_quad9up](../tests/fixtures/strut_parity_geo/stress_density_single_quad9up.tcl) | 2D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 530 | [strut_parity_geo_stress_density_single_quadup](../tests/fixtures/strut_parity_geo/stress_density_single_quadup.tcl) | 2D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 531 | [strut_parity_geo_stress_density_single_sspquad](../tests/fixtures/strut_parity_geo/stress_density_single_sspquad.tcl) | 2D, Static, Step | node_displacement, quad_strain, quad_stress | LoadControl, Plain |
| 532 | [strut_parity_geo_tzsimple1_cyclic](../tests/fixtures/strut_parity_geo/tzsimple1_cyclic.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 533 | [strut_parity_geo_wf_section_2d](../tests/fixtures/strut_parity_geo/wf_section_2d.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain |
| 534 | [strut_parity_geo_wf_section_2d_nd](../tests/fixtures/strut_parity_geo/wf_section_2d_nd.tcl) | 2D, Static, Reversing displacement, Step | node_displacement, section_deformation, section_force | Linear, DisplacementControl, Plain, -nd |
| 535 | [strut_parity_integrator_alpha_os](../tests/fixtures/strut_parity/integrator_alpha_os.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | AlphaOS, UniformExcitation, -dir, -doRayleigh, -mat |
| 536 | [strut_parity_integrator_alpha_os_generalized](../tests/fixtures/strut_parity/integrator_alpha_os_generalized.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | AlphaOSGeneralized, UniformExcitation, -dir, -doRayleigh, -mat |
| 537 | [strut_parity_integrator_alpha_os_generalized_update](../tests/fixtures/strut_parity/integrator_alpha_os_generalized_update.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | AlphaOSGeneralized, UniformExcitation, -dir, -doRayleigh, -mat |
| 538 | [strut_parity_integrator_alpha_os_update](../tests/fixtures/strut_parity/integrator_alpha_os_update.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | AlphaOS, UniformExcitation, -dir, -doRayleigh, -mat |
| 539 | [strut_parity_integrator_backward_euler](../tests/fixtures/strut_parity/integrator_backward_euler.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | BackwardEuler, UniformExcitation, -dir, -doRayleigh, -mat |
| 540 | [strut_parity_integrator_backward_euler_velocity](../tests/fixtures/strut_parity/integrator_backward_euler_velocity.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | BackwardEuler, UniformExcitation, -dir, -doRayleigh, -mat |
| 541 | [strut_parity_integrator_bathe](../tests/fixtures/strut_parity/integrator_bathe.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | Bathe, UniformExcitation, -dir, -doRayleigh, -mat |
| 542 | [strut_parity_integrator_central_difference](../tests/fixtures/strut_parity/integrator_central_difference.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | CentralDifference, UniformExcitation, -dir, -doRayleigh, -mat |
| 543 | [strut_parity_integrator_central_difference_diagonal](../tests/fixtures/strut_parity/integrator_central_difference_diagonal.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | CentralDifference, UniformExcitation, -dir, -doRayleigh, -mat |
| 544 | [strut_parity_integrator_collocation](../tests/fixtures/strut_parity/integrator_collocation.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | Collocation, UniformExcitation, -dir, -doRayleigh, -mat |
| 545 | [strut_parity_integrator_collocation_custom](../tests/fixtures/strut_parity/integrator_collocation_custom.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | Collocation, UniformExcitation, -dir, -doRayleigh, -mat |
| 546 | [strut_parity_integrator_explicit_difference](../tests/fixtures/strut_parity/integrator_explicit_difference.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | ExplicitDifference, UniformExcitation, -dir, -doRayleigh, -mat |
| 547 | [strut_parity_integrator_explicit_multisupport](../tests/fixtures/strut_parity/integrator_explicit_multisupport.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | AlphaOS, AlphaOSGeneralized, CentralDifference, ExplicitDifference, HHTExplicit, KRAlphaExplicit, NewmarkExplicit, MultipleSupport, -dir, -doRayleigh, -mat |
| 548 | [strut_parity_integrator_generalized_alpha](../tests/fixtures/strut_parity/integrator_generalized_alpha.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | GeneralizedAlpha, UniformExcitation, -dir, -doRayleigh, -mat |
| 549 | [strut_parity_integrator_hht_explicit](../tests/fixtures/strut_parity/integrator_hht_explicit.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | HHTExplicit, UniformExcitation, -dir, -doRayleigh, -mat |
| 550 | [strut_parity_integrator_hht_explicit_update](../tests/fixtures/strut_parity/integrator_hht_explicit_update.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | HHTExplicit, UniformExcitation, -dir, -doRayleigh, -mat |
| 551 | [strut_parity_integrator_hht_nonlinear](../tests/fixtures/strut_parity/integrator_hht_nonlinear.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | HHT, UniformExcitation, -dir, -doRayleigh, -mat |
| 552 | [strut_parity_integrator_houbolt](../tests/fixtures/strut_parity/integrator_houbolt.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | Houbolt, UniformExcitation, -dir, -doRayleigh, -mat |
| 553 | [strut_parity_integrator_implicit_multisupport](../tests/fixtures/strut_parity/integrator_implicit_multisupport.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | BackwardEuler, Collocation, GeneralizedAlpha, HHT, Houbolt, Newmark, TRBDF2, WilsonTheta, MultipleSupport, -dir, -doRayleigh, -mat |
| 554 | [strut_parity_integrator_kr_alpha_explicit](../tests/fixtures/strut_parity/integrator_kr_alpha_explicit.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | KRAlphaExplicit, UniformExcitation, -dir, -doRayleigh, -mat |
| 555 | [strut_parity_integrator_kr_alpha_explicit_sparse](../tests/fixtures/strut_parity/integrator_kr_alpha_explicit_sparse.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | KRAlphaExplicit, UniformExcitation, -dir, -doRayleigh, -mat |
| 556 | [strut_parity_integrator_kr_alpha_explicit_update](../tests/fixtures/strut_parity/integrator_kr_alpha_explicit_update.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | KRAlphaExplicit, UniformExcitation, -dir, -doRayleigh, -mat |
| 557 | [strut_parity_integrator_newmark_acceleration](../tests/fixtures/strut_parity/integrator_newmark_acceleration.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | Newmark, UniformExcitation, -dir, -doRayleigh, -mat |
| 558 | [strut_parity_integrator_newmark_displacement](../tests/fixtures/strut_parity/integrator_newmark_displacement.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | Newmark, UniformExcitation, -dir, -doRayleigh, -mat |
| 559 | [strut_parity_integrator_newmark_explicit](../tests/fixtures/strut_parity/integrator_newmark_explicit.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | NewmarkExplicit, UniformExcitation, -dir, -doRayleigh, -mat |
| 560 | [strut_parity_integrator_newmark_velocity](../tests/fixtures/strut_parity/integrator_newmark_velocity.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | Newmark, UniformExcitation, -dir, -doRayleigh, -mat |
| 561 | [strut_parity_integrator_trbdf2](../tests/fixtures/strut_parity/integrator_trbdf2.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | TRBDF2, UniformExcitation, -dir, -doRayleigh, -mat |
| 562 | [strut_parity_integrator_wilson_theta](../tests/fixtures/strut_parity/integrator_wilson_theta.tcl) | 2D, Transient, Step | element_force, node_acceleration, node_displacement, node_velocity | WilsonTheta, UniformExcitation, -dir, -doRayleigh, -mat |
| 563 | [strut_parity_material_bar_slip](../tests/fixtures/strut_parity/material_bar_slip.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 564 | [strut_parity_material_bilin02](../tests/fixtures/strut_parity/material_bilin02.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 565 | [strut_parity_material_bilinear_oil_damper](../tests/fixtures/strut_parity/material_bilinear_oil_damper.tcl) | 2D, Transient, Step | element_basic_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 566 | [strut_parity_material_bilinear_oil_damper_implicit](../tests/fixtures/strut_parity/material_bilinear_oil_damper_implicit.tcl) | 2D, Transient, Step | element_basic_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 567 | [strut_parity_material_bouc_wen](../tests/fixtures/strut_parity/material_bouc_wen.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 568 | [strut_parity_material_concrete04](../tests/fixtures/strut_parity/material_concrete04.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 569 | [strut_parity_material_concrete06](../tests/fixtures/strut_parity/material_concrete06.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 570 | [strut_parity_material_concrete07](../tests/fixtures/strut_parity/material_concrete07.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 571 | [strut_parity_material_confined_concrete01](../tests/fixtures/strut_parity/material_confined_concrete01.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain, -epscu, -varub |
| 572 | [strut_parity_material_coulomb_damper](../tests/fixtures/strut_parity/material_coulomb_damper.tcl) | 2D, Transient, Step | element_basic_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat, -tol |
| 573 | [strut_parity_material_damper](../tests/fixtures/strut_parity/material_damper.tcl) | 2D, Transient, Step | element_basic_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 574 | [strut_parity_material_elastic_asymmetric](../tests/fixtures/strut_parity/material_elastic_asymmetric.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 575 | [strut_parity_material_elastic_bilinear](../tests/fixtures/strut_parity/material_elastic_bilinear.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 576 | [strut_parity_material_elastic_damped](../tests/fixtures/strut_parity/material_elastic_damped.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 577 | [strut_parity_material_elastic_multilinear](../tests/fixtures/strut_parity/material_elastic_multilinear.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain, -strain, -stress |
| 578 | [strut_parity_material_elastic_pp_gap](../tests/fixtures/strut_parity/material_elastic_pp_gap.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 579 | [strut_parity_material_hertzdamp](../tests/fixtures/strut_parity/material_hertzdamp.tcl) | 2D, Transient, Step | element_basic_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 580 | [strut_parity_material_hysteretic_sm](../tests/fixtures/strut_parity/material_hysteretic_sm.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain, -beta, -damage, -degEnv, -negEnv, -pinch, -posEnv, -rotY |
| 581 | [strut_parity_material_hysteretic_sm_xy](../tests/fixtures/strut_parity/material_hysteretic_sm_xy.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain, -pinch, -posEnvXY |
| 582 | [strut_parity_material_imk_bilin](../tests/fixtures/strut_parity/material_imk_bilin.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 583 | [strut_parity_material_imk_pinching](../tests/fixtures/strut_parity/material_imk_pinching.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 584 | [strut_parity_material_init_strain](../tests/fixtures/strut_parity/material_init_strain.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 585 | [strut_parity_material_init_stress](../tests/fixtures/strut_parity/material_init_stress.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 586 | [strut_parity_material_maxwell](../tests/fixtures/strut_parity/material_maxwell.tcl) | 2D, Transient, Step | element_basic_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 587 | [strut_parity_material_mod_imk_pinching](../tests/fixtures/strut_parity/material_mod_imk_pinching.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 588 | [strut_parity_material_multilinear](../tests/fixtures/strut_parity/material_multilinear.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 589 | [strut_parity_material_pinching4_cycle](../tests/fixtures/strut_parity/material_pinching4_cycle.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 590 | [strut_parity_material_pinching4_energy](../tests/fixtures/strut_parity/material_pinching4_energy.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 591 | [strut_parity_material_py_simple2](../tests/fixtures/strut_parity/material_py_simple2.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 592 | [strut_parity_material_py_simple2_transient](../tests/fixtures/strut_parity/material_py_simple2_transient.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 593 | [strut_parity_material_py_simple3](../tests/fixtures/strut_parity/material_py_simple3.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 594 | [strut_parity_material_py_simple3_transient](../tests/fixtures/strut_parity/material_py_simple3_transient.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 595 | [strut_parity_material_qb_sand_cpt](../tests/fixtures/strut_parity/material_qb_sand_cpt.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 596 | [strut_parity_material_reinforcing_steel](../tests/fixtures/strut_parity/material_reinforcing_steel.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 597 | [strut_parity_material_reinforcing_steel_buckling](../tests/fixtures/strut_parity/material_reinforcing_steel_buckling.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain, -CMFatigue, -DMBuck, -IsoHard, -MPCurveParams |
| 598 | [strut_parity_material_self_centering](../tests/fixtures/strut_parity/material_self_centering.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 599 | [strut_parity_material_series](../tests/fixtures/strut_parity/material_series.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain, -iter |
| 600 | [strut_parity_material_steel02_fatigue](../tests/fixtures/strut_parity/material_steel02_fatigue.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 601 | [strut_parity_material_steel4](../tests/fixtures/strut_parity/material_steel4.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain, -asym, -init, -iso, -kin, -mem, -ult |
| 602 | [strut_parity_material_steel_brb](../tests/fixtures/strut_parity/material_steel_brb.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 603 | [strut_parity_material_steel_mp](../tests/fixtures/strut_parity/material_steel_mp.tcl) | 2D, Static, Reversing displacement, Step | element_basic_force, element_force, node_displacement | DisplacementControl, Plain |
| 604 | [strut_parity_material_tz_sand_cpt](../tests/fixtures/strut_parity/material_tz_sand_cpt.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement | DisplacementControl, Plain, -dir, -mat |
| 605 | [strut_parity_material_viscoelastic_gap](../tests/fixtures/strut_parity/material_viscoelastic_gap.tcl) | 2D, Transient, Step | element_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 606 | [strut_parity_material_viscous_damper](../tests/fixtures/strut_parity/material_viscous_damper.tcl) | 2D, Transient, Step | element_basic_force, node_displacement, node_velocity | Newmark, Plain, -dir, -mat |
| 607 | [strut_parity_uniaxial_bilin](../tests/fixtures/strut_parity/uniaxial_bilin.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 608 | [strut_parity_uniaxial_concrete02_tension](../tests/fixtures/strut_parity/uniaxial_concrete02_tension.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 609 | [strut_parity_uniaxial_concretecm](../tests/fixtures/strut_parity/uniaxial_concretecm.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat, -GapClose |
| 610 | [strut_parity_uniaxial_elasticbilin](../tests/fixtures/strut_parity/uniaxial_elasticbilin.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 611 | [strut_parity_uniaxial_elasticpp_asym](../tests/fixtures/strut_parity/uniaxial_elasticpp_asym.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 612 | [strut_parity_uniaxial_ent](../tests/fixtures/strut_parity/uniaxial_ent.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 613 | [strut_parity_uniaxial_fatigue](../tests/fixtures/strut_parity/uniaxial_fatigue.tcl) | 3D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | Linear, DisplacementControl, Plain, -E0, -m, -max, -min, -GJ |
| 614 | [strut_parity_uniaxial_fatigue_2d](../tests/fixtures/strut_parity/uniaxial_fatigue_2d.tcl) | 2D, Static, Reversing displacement, Step | element_force, node_displacement, node_reaction, section_deformation, section_force | Linear, DisplacementControl, Plain, -E0, -m, -max, -min |
| 615 | [strut_parity_uniaxial_hardening](../tests/fixtures/strut_parity/uniaxial_hardening.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 616 | [strut_parity_uniaxial_hysteretic](../tests/fixtures/strut_parity/uniaxial_hysteretic.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 617 | [strut_parity_uniaxial_hysteretic_asym](../tests/fixtures/strut_parity/uniaxial_hysteretic_asym.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat, -alpha |
| 618 | [strut_parity_uniaxial_hysteretic_smooth](../tests/fixtures/strut_parity/uniaxial_hysteretic_smooth.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat, -alpha |
| 619 | [strut_parity_uniaxial_minmax](../tests/fixtures/strut_parity/uniaxial_minmax.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat, -max, -min |
| 620 | [strut_parity_uniaxial_modimk_peak_oriented](../tests/fixtures/strut_parity/uniaxial_modimk_peak_oriented.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 621 | [strut_parity_uniaxial_parallel](../tests/fixtures/strut_parity/uniaxial_parallel.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat, -factors |
| 622 | [strut_parity_uniaxial_ratchet](../tests/fixtures/strut_parity/uniaxial_ratchet.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 623 | [strut_parity_uniaxial_steel02_iso_init](../tests/fixtures/strut_parity/uniaxial_steel02_iso_init.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 624 | [strut_parity_uniaxial_steelmpf](../tests/fixtures/strut_parity/uniaxial_steelmpf.tcl) | 2D, Static, Reversing displacement, Step | element_deformation, element_force, node_displacement, node_reaction | DisplacementControl, Plain, -dir, -mat |
| 625 | [strut_shell_element_asdshellq4](../tests/fixtures/opensees/strut_shell_element_check/model.tcl) | 3D, Replay incomplete, Step | — | — |
| 626 | [strut_shell_element_asdshellq4_corotational](../tests/fixtures/opensees/strut_shell_element_check/model.tcl) | 3D, Replay incomplete, Step | — | — |
| 627 | [strut_shell_element_shelldkgq](../tests/fixtures/opensees/strut_shell_element_check/model.tcl) | 3D, Replay incomplete, Step | — | — |
| 628 | [strut_shell_element_shelldkgt](../tests/fixtures/opensees/strut_shell_element_check/model.tcl) | 3D, Replay incomplete, Step | — | — |
| 629 | [strut_shell_element_shellnldkgq](../tests/fixtures/opensees/strut_shell_element_check/model.tcl) | 3D, Replay incomplete, Step | — | — |
| 630 | [truss_braced_columns_rayleigh_damping](../tests/validation/truss_braced_columns_rayleigh_damping/truss_braced_columns_rayleigh_damping.json) | 3D, transient_nonlinear | node_displacement, node_reaction | — |

## Prescribed paths

The [harness path documentation](harness.md#prescribed-material-paths) describes J2Plasticity, ElasticOrthotropic, plastic-damage concrete, ASDConcrete3D, NDFiber, WFSection2d, RCSection2d, Elliptical2 and Iso2spring paths. The ENT and weighted Parallel tests in [test_ent_parallel.py](../tests/unit/test_ent_parallel.py) also drive the materials directly.
