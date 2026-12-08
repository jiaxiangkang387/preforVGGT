"""Review comparison must catch identity errors, invalid data and count changes."""
import copy
import itertools
import pytest
from compare_review_results import compare, SUPPORTS, SAMPLERS


def fixture():
    return [dict(support=s, sampler=m, input_frames=str(n), global_scale='1.2',
                 rmse_m='.16', absrel_percent='4.1', scale_cv_percent='1.4',
                 calibration_pixels='460071', evaluation_pixels='997407',
                 grid_coverage_percent='70.17')
            for s,m,n in itertools.product(SUPPORTS,SAMPLERS,(10,20,40))]


def test_reordered_valid_rows_are_matched_by_identity():
    rows=fixture()
    assert len(compare(list(reversed(rows)),rows))==126


def test_duplicate_or_missing_run_cannot_hide_in_18_rows():
    rows=fixture(); invalid=copy.deepcopy(rows); invalid[-1]=invalid[0]
    with pytest.raises(ValueError,match='Duplicate'): compare(invalid,rows)


def test_single_pixel_difference_fails_without_relative_tolerance():
    rows=fixture(); invalid=copy.deepcopy(rows); invalid[0]['evaluation_pixels']='997408'
    with pytest.raises(ValueError,match='mismatch'):compare(invalid,rows)


def test_nonfinite_or_fractional_counts_are_rejected():
    rows=fixture()
    for metric,value in [('rmse_m','nan'),('calibration_pixels','460071.5')]:
        invalid=copy.deepcopy(rows); invalid[0][metric]=value
        with pytest.raises(ValueError):compare(invalid,rows)


def test_float_roundoff_is_allowed_but_material_error_is_not():
    rows=fixture(); actual=copy.deepcopy(rows);actual[0]['rmse_m']='0.16000000000001'
    compare(actual,rows)
    actual[0]['rmse_m']='0.161'
    with pytest.raises(ValueError,match='mismatch'):compare(actual,rows)
