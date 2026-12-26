import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TunCase · Assistant juridique",
  description: "Assistant de recherche dans le Code des sociétés commerciales tunisien.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="fr"><body>{children}</body></html>;
}
