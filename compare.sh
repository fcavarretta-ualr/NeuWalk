python3 compare_datasets.py morphologies/synthetic/aPC/PYR morphologies/natural/aPC/PYR --min-variance-ratio 1.5 --min-relative-mean-diff 0.1
python3 compare_datasets.py morphologies/synthetic/aPC/SL morphologies/natural/aPC/SL --min-variance-ratio 1.5 --min-relative-mean-diff 0.1

python3 compare_datasets.py morphologies/synthetic/OB/MITRAL morphologies/natural/OB/MITRAL --min-variance-ratio 1.5 --min-relative-mean-diff 0.1
python3 compare_datasets.py morphologies/synthetic/OB/TUFTED morphologies/natural/OB/TUFTED --min-variance-ratio 1.5 --min-relative-mean-diff 0.1

python3 compare_datasets.py morphologies/synthetic/Neocortex/PYR morphologies/natural/Neocortex/PYR --min-variance-ratio 1.5 --min-relative-mean-diff 0.1 --merge-oblique-into-apical

python3 compare_datasets.py morphologies/synthetic/Neocortex/PYR morphologies/natural/Neocortex/PYR --min-variance-ratio 1.5 --min-relative-mean-diff 0.1
