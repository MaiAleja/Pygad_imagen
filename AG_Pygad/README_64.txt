README — Pasos para correr en 64x64
1) Copia estos 2 archivos en tu proyecto, reemplazando los existentes:
   - src/configs.py
   - src/main.py
2) Verifica que tu imagen objetivo esté en: data/target.png
3) Corre primero un sanity rápido:
   python src/main.py --exp-name galaxy_64_fast --target .\data\target.png --outdir .\outputs
4) Luego calidad:
   python src/main.py --exp-name galaxy_64_hq   --target .\data\target.png --outdir .\outputs
   python src.main.py --exp-name galaxy_64_moregens --target .\data\target.png --outdir .\outputs
5) Compara PSNR/MSE en los *_metrics.json y la imagen *_best.png en outputs/.
