import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import Nav from './Nav'
import Landing from './landing/Landing'
import { Login, Register } from './pages/Account'
import Scan from './pages/Scan'
import Live from './pages/Live'
import Report from './pages/Report'
import { authService } from './api'
import './pages/pages.css'

// only lets logged in users through
const Private = ({ children }) => (authService.isAuthenticated() ? children : <Navigate to="/login" replace />)

// if youre already logged in theres no point showing login/register
const Public = ({ children }) => (authService.isAuthenticated() ? <Navigate to="/scan" replace /> : children)

export default function App() {
  return (
    <BrowserRouter>
      <Nav />
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/login" element={<Public><Login /></Public>} />
        <Route path="/register" element={<Public><Register /></Public>} />
        <Route path="/scan" element={<Private><Scan /></Private>} />
        <Route path="/scan/:jobId" element={<Private><Live /></Private>} />
        <Route path="/analysis/:jobId" element={<Private><Report /></Private>} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}
