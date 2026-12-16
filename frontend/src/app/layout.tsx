import type { Metadata } from "next";
import "./globals.css";
import { AppProvider } from "@/components/AppContext";
import { TopShell } from "@/components/TopShell";
import { AiConfigModal, BudgetXIModal, ShortlistModal } from "@/components/Modals";

export const metadata: Metadata = {
  title: "New Galácticos — AI Football Scouting & Video Analytics",
  description:
    "Next-generation football scouting workstation uniting 3 trained ML/DL models, RF-DETR/ByteTrack video analysis, and pluggable AI APIs.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" dir="ltr" data-theme="dark" suppressHydrationWarning>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="min-h-screen antialiased">
        {/* Ambient blurred orbs & grid */}
        <div className="ng-bg" aria-hidden="true">
          <div className="ng-orb ng-orb-a" />
          <div className="ng-orb ng-orb-b" />
          <div className="ng-orb ng-orb-c" />
          <div className="ng-grid-lines" />
        </div>

        <AppProvider>
          <TopShell />
          <main className="relative z-10 mx-auto max-w-[1260px] px-4 py-6 sm:px-6 sm:py-8">
            {children}
          </main>
          <AiConfigModal />
          <BudgetXIModal />
          <ShortlistModal />
        </AppProvider>
      </body>
    </html>
  );
}
