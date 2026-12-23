# Releasing POORIA Vision

1. Bump `VERSION`, `pooria.json`, and `backend/pyproject.toml`.
2. Update `CHANGELOG.md` with verified test and benchmark evidence.
3. Run `make test` and `make bench` locally and confirm clean CI on `main`.
4. Create and push a version tag:
   ```sh
   git tag -a v0.1.0 -m "POORIA Vision v0.1.0"
   git push origin v0.1.0
   ```
5. `.github/workflows/release.yml` automatically:
   - Fetches pinned `pooria-language` and builds the Linux x86_64 `pooria-vision` binary
   - Builds the `pooria-vision-backend` Python wheel and sdist
   - Runs the full test suite (`bash tests/run_all.sh`)
   - Packages the release tarball (`pooria-vision-<version>-linux-x86_64.tar.gz`) with `SHA256SUMS.txt`
   - Publishes the GitHub Release with attached artifacts
