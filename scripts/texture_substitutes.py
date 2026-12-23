"""Static HD substitutes where the original catalog has no exact texture. No extraction aliases."""

from pathlib import Path

SURFACES = {
    "flowers4": "blumen_blau_128",
    "strauch3a": "strauch_gruen_2",
    "st_fein_03f_1n_blaurautensatinklein": "st_ao_stoffblauflaeche_aa",
    "sf_mrwr_1a_1n_gschm_fenst": "sf_mrwr_1a_1n_gschm_fenst2",
    "hz_brtt_06c_1n_hellebretter": "hz_brtt_06d_1n_hellebretter",
    "sf_mrwr_11k_1n_schlieren": "sf_wh_steinsokel01",
    "sf_dach_schmiede_01": "dc_schindeln_aa",
    "boden_schmiede_g01": "sf_wd_schmiedehof_vd",
    "sf_tr02": "sf_tr",
    "tuer_wache1": "hz_haustuer_aa",
    "dc_schindeln_balken01": "dc_schn_04b_1n_schindeln_balken",
    "sf_mrwr_09h_1n_a_sharp": "sf_kirche_granit_flaeche_v02",
    "vg_nm_big_laub_a_s03": "vg_nm_laub_buche_s02_s",
    "muenztextur3": "mt_gold_01a_1n_gold",
    "muenztextur2": "mt_gold_09a_1n_gebuerstet",
    "st_tchr_03g_1n_gelbbraundunk": "st_fein_01a_1n_satinbraun",
    "hz_ornm_18a_1n_ausflch11a": "hz_ornm_04a_1n_dunklesornament",
    "gl_fnst_01a_1n_tischler": "gl_ao_fenster_holz_aa",
    "sf_mrwr_07e_1n_kellerboden": "sf_stein_kacheln_aa",
    "sf_mrwr_07f_1n_kellerbodenrisse": "sf_stein_kacheln_ab",
    "sf_mrwr_07g_1n_kellerbodenpfeutz": "sf_stein_kacheln_ac",
    "sch_statuen": "marmor1b",
    "taube": "stoff_tuch_grauweiss",
    **{f"bd_hz_0{i}": "hz_brtt_04a_1n_mittlerebretter" for i in range(1, 7)},
}
COSTUMES = {
    "baeuerin": "bauerin",
    "dick1": "dicker",
    "prister": "priester",
    "magt": "magd",
    "miner1": "bergmann",
    "miner2": "bergmann2",
    "miner3": "bergmann3",
    "armbrustschuetze": "offizier",
    "hellebardentraeger": "offizier",
    "bettler3": "bettler2",
    "dieb3": "dieb2",
}
# The older segmented outfits use a full UV square for each garment, not an atlas.
GARMENTS = {
    "torso": "stoff3",
    "hose": "stoff_dreckig1",
    "hhose": "stoff_dreckig1",
    "rock": "stoff2",
    "hrock": "stoff2",
    "fus": "st_grob_02a_1n_schwarzesleder",
    "schuh": "st_grob_02a_1n_schwarzesleder",
}


def substitute(stem: str, index: dict[str, Path]) -> Path | None:
    if stem in SURFACES:
        return index.get(SURFACES[stem])
    role, _, part = stem.partition("_")
    if part:
        return index.get(GARMENTS.get(part, ""))
    prefix = COSTUMES.get(role, role) + "_body_"
    return next((p for key, p in index.items() if key.startswith(prefix)), None)
