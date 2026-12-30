# The Metal driver of the Nothing Phone (2)

A fork of [NativeMetal](https://github.com/UniXNU/NativeMetal), branch `pong`, for the Adreno 730 (chip id 0x07030002, in Mesa `FD725`, a7xx gen 1) in macOS 27.3.
The kernel side, the build and the tests on the phone are in the port's own repository. Nothing here is meant to replace NativeMetal: what is of use to
others should go there.

Main differences from NativeMetal at 2ff51c4:

- the tables, sorting pass, resolve engine and tile sizes of this chip;
- exact math in the shader compiler: infinity, NaN, -0, half division, the rounding error of a product;
- textures and argument buffers in structs, layered passes, 3D levels, depth arrays, 4-sample depth;
- indirect command buffers and MTLIO;
- shader caches that survive a refused `fsync`, one key per driver build.

Taken over from open pull requests of NativeMetal, with thanks, some of them changed: 86 and 153 (zus12873), 98 (BapiGso), 110 (daggeryu), 117 (nwjq), 118 (Tinnci),
121 (Weverses), 146 (7HE-W0R1D), 148 (TongHuaQWQ, one part), 158 and 160 (DinnerABC), 162 and 163 (InSnh-Gd), 164 (wf1nder).
Eight commits by rpone come from NativeMetal's branches `night/integration` and `night/idle-power`.

Only tried on this one phone. Licence as NativeMetal's.
