def test_kpruning_imports():
    import kpruning
    assert kpruning.__version__


def test_originals_import(orig_mpv, orig_kernel):
    assert hasattr(orig_mpv.pruning, "MPV_SPV_sequence")
    assert hasattr(orig_kernel.kedmd, "KernelEDMD_exact")
