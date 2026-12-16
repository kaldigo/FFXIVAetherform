# Overlay shader sync hardening (historical)

This records the shared-shader implementation. See [appearance](appearance.md) for the current private shader paths and Legacy Tattoo binding.

The shader renderer is retained. The abandoned dynamic texture prototype is not included.

Missing mask/palette resources, non-finite samples or layer controls, invalid premultiplied palette pixels and non-finite mip bias skip the affected composition. Mask coverage is bounded to [0,1], recovered palette RGB is bounded to [0,1], and unused palette layers are not sampled. A missing palette does not erase an earlier valid Hair/Highlights layer. All four layers use the same guarded helper for every overlay definition.

Valid fixed colours still paint encoded diffuse before native skin shading. Hair/Highlights retain the Aetherstripe-linked diffuse-squared calculation on face and body, including saved Highlights mode 4. Native skin shader identity, material layout, decal instructions, pre-decal base/opacity capture and final decal composition are retained. The native legacy tattoo stays above dynamic ink.

Validation:

- 16 D3D11 WARP execution regressions cover reference colours, face/body Highlights, palette filtering, layer order, native decal coverage, missing resources, poisoned unused palettes, malformed samples and isolated invalid layer controls.
- All 240 patched pixel variants are accepted by D3D11 WARP. Catalogue checks verify disabled defaults, material resource ownership and native decal capture for each variant.
- All 533 non-shader catalogue assets, overlay definitions, source palettes and 256 model recipes are unchanged from testing 0.4.0.94.
- The appearance integration check reconstructs a receiver resource graph solely from files indexed inside the Penumbra mod, retaining native material keys/samplers and shader identity.

Run `python tools/appearance/test_shader_colours.py`, `python tools/appearance/check_catalogue.py assets/appearance.zip`, `python -m unittest discover -s tests -p test_overlay_catalogue.py -v` and `dotnet run --project tools/appearance-check/Check.csproj -c Release -- assets/appearance.zip`.

These are controlled GPU and resource-publication checks. A live receiver reproduction of the reported white head is still needed to establish whether this addresses its cause; no change to a sync plugin or its transfer policy is included.

Catalogue SHA-256: `6f59a458980a411f7b075225290293a76fa0becc17313746742eccef1fe096d8`

Shader SHA-256: `48e470f298668ed3c1c1f054032068fd4a1230c05a9e8cf57776ea6db0f22cc2`
