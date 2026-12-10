# Stage K-2 relative admission fixture

Self-authored, deterministic, CC0 metadata fixture for the Stage K-2 relative
admission gate (design `docs/design/stage-k-relative-data-discovery.md` §2/§6).

It contains only admission artifacts derived from code: a frozen
preregistration, a reviewed relative request, the four CALIBRATION=RELATIVE_ONLY
evidence sections, a controlled start receipt and this manifest.  No real
intensity bytes, PRIDE archive members, local paths or network results are
present.  The K-1 synthetic product bundle and the K-3 synthetic network fixture
are referenced by digest and reconstructed from the library modules.

A `GO` in this fixture is a *relative* admission only: `relative_fit_ready`
opens for the reviewed request while the absolute `fit_ready` / `identify_ready`
gates stay false, numeric entry is guarded and no hidden E05 truth is loaded.
