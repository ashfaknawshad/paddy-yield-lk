import pandas as pd
import pytest

from src.districts import DISTRICTS, normalise_district
from src.parse_dcs import WIDE_COLUMNS, check_row, parse_row, to_long
from src.utils import Season, parse_season
from src.weather import to_seasonal


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2009Yala.pdf", Season("Yala", 2009)),
        ("2018/2019 Maha", Season("Maha", 2019)),
        ("2018_19Maha.pdf", Season("Maha", 2019)),
        ("PADDY STATISTICS - BY DISTRICT - 2009  YALA  SEASON", Season("Yala", 2009)),
        ("MAHA SEASON 2016/2017", Season("Maha", 2017)),
        ("201718Maha_Metric.pdf", Season("Maha", 2018)),
        ("maha2015-16--metricunits.pdf", Season("Maha", 2016)),
        ("2014yala(MT).pdf", Season("Yala", 2014)),
        ("no season here", None),
    ],
)
def test_parse_season(text, expected):
    assert parse_season(text) == expected


def test_season_order_and_label():
    maha, yala = Season("Maha", 2019), Season("Yala", 2019)
    assert maha.order < yala.order < Season("Maha", 2020).order
    assert maha.label == "2018/19 Maha"
    assert yala.label == "2019 Yala"


@pytest.mark.parametrize("raw", ["Moneragala", "NUWARA-ELIYA", "Mulativu", "trincomalee"])
def test_normalise_district_aliases(raw):
    assert normalise_district(raw) in DISTRICTS


def test_normalise_rejects_totals():
    assert normalise_district("Sri Lanka") is None


GOOD_LINE = "Anuradhapura 50,000 20,000 5,000 75,000 49,000 19,000 4,500 72,500 5,000 4,000 3,000 4,580 332,050"


def test_parse_row_good_line():
    district, nums = parse_row(GOOD_LINE)
    assert district == "Anuradhapura"
    assert len(nums) == 13
    assert nums[3] == 75000.0


def test_parse_row_dash_is_zero():
    district, nums = parse_row("Colombo - 1,000 2,000 3,000 - 900 1,800 2,700 - 3,500 3,000 3,167 8,550")
    assert district == "Colombo"
    assert nums[0] == 0.0 and nums[4] == 0.0


def test_parse_row_ignores_non_district_lines():
    assert parse_row("Sri Lanka 1 2 3") is None
    assert parse_row("MAJOR SCHEMES MINOR SCHEMES") is None


def test_check_row_flags_bad_totals():
    _, nums = parse_row(GOOD_LINE)
    rec = dict(zip(WIDE_COLUMNS, nums))
    assert check_row(rec) == []
    rec["sown_all"] = 90000
    assert any("sown" in p for p in check_row(rec))


def test_to_long_drops_empty_schemes():
    _, nums = parse_row("Colombo - 1,000 2,000 3,000 - 900 1,800 2,700 - 3,500 3,000 3,167 8,550")
    wide = pd.DataFrame([{"cult_year": 2019, "season": "Yala", "district": "Colombo",
                          "source_file": "x.pdf", **dict(zip(WIDE_COLUMNS, nums))}])
    long = to_long(wide)
    assert set(long["scheme"]) == {"minor", "rainfed"}
    assert long["season_label"].iloc[0] == "2019 Yala"


def test_to_seasonal_assigns_maha_to_next_year():
    rows = []
    for year, month in [(2018, 10), (2018, 11), (2018, 12), (2019, 1), (2019, 2), (2019, 3)]:
        rows.append({"district": "Kandy", "year": year, "month": month, "rain_mm": 100.0,
                     "T2M": 25, "T2M_MAX": 30, "T2M_MIN": 20, "RH2M": 80, "ALLSKY_SFC_SW_DWN": 5})
    seasonal = to_seasonal(pd.DataFrame(rows), [10, 11, 12, 1, 2, 3], [4, 5, 6, 7, 8, 9])
    assert len(seasonal) == 1
    assert seasonal.iloc[0]["cult_year"] == 2019
    assert seasonal.iloc[0]["rain_mm"] == 600.0


def test_find_pdf_links_filters_paddy_season_pdfs():
    from src.download_dcs import find_pdf_links

    html = (
        '<a href="/Resource/en/Agriculture/paddystatistics/PaddyStatsPages/2009Yala.pdf">View</a>'
        '<a href="/Resource/en/Agriculture/paddystatistics/PaddyStatsPages/2018_2019Maha.pdf">View</a>'
        '<a href="/Resource/en/Other/report2019.pdf">Other</a>'
    )
    links = find_pdf_links(html, "https://www.statistics.gov.lk")
    assert len(links) == 2
    assert all(link.startswith("https://www.statistics.gov.lk/Resource/") for link in links)
