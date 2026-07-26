# Group Definition Version Registry

## Current active version

- Version ID: `v3_refined_ambiguous_subset_2026-07-25`
- Effective date: 2026-07-25
- Authoritative implementation: `scripts/did_common.py::assign_july_group`

### Mapping

- `Cancelled`:
  - `cancel_type_strict == cancelled_permanent_strict`
- `Reinstated`:
  - `cancel_type_strict == cancelled_reinstated_strict`, or
  - `cancel_type_strict == ambiguous_or_other` and
    `detailed_status in {Unfrozen (confirmed), Renewed after delay, Unfrozen}`
- `Still Frozen`:
  - `detailed_status == frozen`
- Main regressions:
  - Include `Cancelled` and `Reinstated`
  - Exclude `Still Frozen`

## Notes

- Any file using Jul-1 wording (`Cancelled` includes cancel-then-reinstated;
  `Reinstated` = freeze-only) must be treated as legacy documentation.
- For advisor/manuscript reporting, this registry and `did_common.py` control
  terminology.
