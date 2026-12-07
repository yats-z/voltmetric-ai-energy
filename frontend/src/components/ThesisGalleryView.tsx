"use client";

import { useState } from "react";
import { Download, FileText, Maximize2, X } from "lucide-react";
import { api, type FigureItem, type FiguresPayload } from "@/lib/api";

interface Props {
  artifacts: FiguresPayload;
}

export function ThesisGalleryView({ artifacts }: Props) {
  const [category, setCategory] = useState<string>("ALL");
  const [zoomed, setZoomed] = useState<FigureItem | null>(null);

  const categories = ["ALL", "EDA", "Experiment", "XAI", "Statistics"];
  const filtered =
    category === "ALL"
      ? artifacts.figures
      : artifacts.figures.filter((f) => f.category === category);

  return (
    <div className="space-y-6">
      {/* Direct Report Downloads */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-base font-bold text-slate-900">
          Unduh Tabel & Laporan Siap Tempel untuk Bab 4 Skripsi / Artikel Jurnal
        </h3>
        <p className="text-xs text-slate-500 mt-1">
          Semua tabel komparasi, uji statistik Wilcoxon, dan ringkasan EDA diekspor otomatis dari pipeline penelitian yang dapat direproduksi.
        </p>
        <div className="mt-4 flex flex-wrap gap-2.5">
          {artifacts.reports.map((rep) => (
            <a
              key={rep.filename}
              href={api.assetUrl(rep.url)}
              download={rep.filename}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-800 transition hover:border-blue-400 hover:bg-blue-50 hover:text-blue-700"
            >
              <FileText className="h-3.5 w-3.5 text-blue-600" />
              {rep.filename}
              <Download className="h-3 w-3 text-slate-400" />
            </a>
          ))}
        </div>
      </div>

      {/* Category Filter */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-base font-bold text-slate-900">
          Galeri Grafik Resolusi Tinggi (300 DPI — {filtered.length} Gambar)
        </h3>
        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 text-xs font-semibold">
          {categories.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCategory(cat)}
              className={`rounded-md px-3 py-1.5 transition cursor-pointer ${
                category === cat
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {cat === "ALL" ? "Semua" : cat}
            </button>
          ))}
        </div>
      </div>

      {/* Figure Grid */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {filtered.map((fig) => (
          <div
            key={fig.filename}
            className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs flex flex-col"
          >
            <div className="relative bg-slate-100 p-3 flex items-center justify-center h-64 group">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={api.assetUrl(fig.url)}
                alt={fig.title}
                className="max-h-full max-w-full object-contain rounded"
              />
              <button
                type="button"
                onClick={() => setZoomed(fig)}
                className="absolute right-3 top-3 rounded-lg bg-slate-900/80 p-2 text-white opacity-0 transition group-hover:opacity-100 cursor-pointer"
                title="Perbesar Grafik"
              >
                <Maximize2 className="h-4 w-4" />
              </button>
            </div>
            <div className="p-4 flex items-center justify-between gap-3 border-t border-slate-100">
              <div>
                <span className="inline-block rounded bg-blue-50 px-2 py-0.5 text-[11px] font-semibold text-blue-700">
                  {fig.chapter}
                </span>
                <h4 className="mt-1 text-xs font-bold text-slate-900">{fig.title}</h4>
                <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                  {fig.filename} ({fig.size_kb} KB • 300 DPI)
                </p>
              </div>
              <a
                href={api.assetUrl(fig.url)}
                download={fig.filename}
                className="shrink-0 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 inline-flex items-center gap-1.5"
              >
                <Download className="h-3.5 w-3.5" />
                PNG
              </a>
            </div>
          </div>
        ))}
      </div>

      {/* Lightbox Modal */}
      {zoomed && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4"
          onClick={() => setZoomed(null)}
        >
          <div
            className="max-w-5xl w-full rounded-xl bg-white p-4 shadow-2xl space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <div>
                <h4 className="text-sm font-bold text-slate-900">{zoomed.title}</h4>
                <p className="text-xs text-slate-500 font-mono">{zoomed.filename}</p>
              </div>
              <button
                type="button"
                onClick={() => setZoomed(null)}
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 cursor-pointer"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="max-h-[75vh] overflow-auto flex justify-center bg-slate-50 rounded-lg p-2">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={api.assetUrl(zoomed.url)}
                alt={zoomed.title}
                className="max-h-[72vh] object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
