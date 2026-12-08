// React for the locked preview of React replies (see reactPage.ts). Vite bundles this file on its own, as a classic
// script (`?worker&url`). The chat fetches that script and inlines it into the preview page, because the preview's CSP
// allows no network requests, not even to this site.
import React from 'react';
import * as ReactDOM from 'react-dom';
import * as ReactDOMClient from 'react-dom/client';
import * as JSX from 'react/jsx-runtime';

(globalThis as unknown as { __kaniReact: unknown }).__kaniReact = { React, ReactDOM, ReactDOMClient, JSX };
