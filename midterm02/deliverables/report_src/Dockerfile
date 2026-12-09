# Report build image: python-docx (write .docx), LibreOffice Writer (docx -> pdf), fonts close to the Midterm01 Word report.
#   sg docker -c "docker build -t midterm02_report:lo deliverables/report_src"
# TW-MOE-Std-Kai stands in for DFKaiShu (標楷體); Liberation Serif is metric-compatible with Times New Roman.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      libreoffice-writer libreoffice-math python3-docx python3-matplotlib python3-numpy python3-pil \
      fonts-moe-standard-kai fonts-noto-cjk fonts-liberation fonts-dejavu-core poppler-utils fontconfig \
    && rm -rf /var/lib/apt/lists/*
COPY fonts.conf /etc/fonts/local.conf
RUN fc-cache -f >/dev/null
WORKDIR /work
