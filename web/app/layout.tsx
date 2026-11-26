import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Manual Assistant",
  description: "Retrieve figures and tables from technical repair manuals, with page citations.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full">{children}</body>
    </html>
  );
}
