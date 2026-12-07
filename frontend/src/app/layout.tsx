import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VoltMetric AI — Industrial Energy Forecasting & Comparative ML Research",
  description:
    "Platform Analisis Komparasi Machine Learning, Explainable AI (SHAP), dan Prediksi Konsumsi Energi Industri & Estimasi Emisi CO2 berbasis UCI Steel Industry Dataset.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id">
      <body className="min-h-screen antialiased bg-slate-50 text-slate-900 font-sans">
        {children}
      </body>
    </html>
  );
}
