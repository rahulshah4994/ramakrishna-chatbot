/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        saffron: {
          50:  "#fdf3e7",
          100: "#fae6cf",
          400: "#f4a455",
          500: "#e8832a",
          600: "#d4721f",
        },
        maroon: {
          50:  "#fdf2f2",
          400: "#a83e3e",
          500: "#7b2d2d",
          600: "#5a1f1f",
          700: "#3d1414",
          800: "#2a0d0d",
          900: "#1a0808",
        },
      },
      fontFamily: {
        sans:  ["Inter", "system-ui", "sans-serif"],
        serif: ["Georgia", "Times New Roman", "serif"],
      },
      animation: {
        "fade-in":     "fadeIn .2s ease-out",
        "slide-in":    "slideIn .25s ease-out",
        blink:         "blink .7s step-end infinite",
      },
      keyframes: {
        fadeIn:   { from: { opacity: 0, transform: "translateY(4px)" },   to: { opacity: 1, transform: "translateY(0)" } },
        slideIn:  { from: { opacity: 0, transform: "translateX(20px)" },  to: { opacity: 1, transform: "translateX(0)" } },
        blink:    { "0%,100%": { opacity: 1 }, "50%": { opacity: 0 } },
      },
    },
  },
  plugins: [],
};
